import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
COMPARE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR.parent
for path in [PROJECT_DIR, WORKSPACE_DIR / 'RWKV-UNet-main']:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.nn.modules.loss import CrossEntropyLoss
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm

from datasets.dataset_cbas import CBAS_dataset, RandomGenerator
from models.traditional_unet import TraditionalUNet
from trainer import evaluate_cbas_pixel_metrics, log_train_visuals
from utils import DiceLoss


def set_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False


def build_output_dir(args):
    exp_name = (
        f'traditional_unet_CBAS{args.img_size}'
        f'_epo{args.max_epochs}_iter{args.max_iterations}'
        f'_bs{args.batch_size}_lr{args.base_lr}_seed{args.seed}'
    )
    output_dir = COMPARE_DIR / 'outputs' / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return exp_name, output_dir


def save_args(args, output_dir):
    args_path = output_dir / 'args.json'
    with args_path.open('w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)


def train(args):
    set_seed(args.seed, bool(args.deterministic))
    exp_name, output_dir = build_output_dir(args)
    save_args(args, output_dir)

    logging.basicConfig(
        filename=str(output_dir / 'log.txt'),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    train_dataset = CBAS_dataset(
        base_dir=args.root_path,
        split='train',
        transform=transforms.Compose([RandomGenerator(output_size=[args.img_size, args.img_size])]),
    )
    val_dataset = CBAS_dataset(base_dir=args.root_path, split='test_vol', transform=None)
    logging.info('The length of train set is: %d', len(train_dataset))
    logging.info('The length of val set is: %d', len(val_dataset))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    valloader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )

    model = TraditionalUNet(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        base_channels=args.base_channels,
    ).cuda()
    if args.n_gpu > 1:
        model = nn.DataParallel(model)

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=args.base_lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_iterations, eta_min=args.eta_min)
    writer = SummaryWriter(str(output_dir / 'tb'))

    iter_num = 0
    best_miou = 0.0
    stop_training = False
    logging.info('%d iterations per epoch. %d max iterations', len(trainloader), args.max_iterations)
    logging.info('%d val iterations per epoch', len(valloader))

    iterator = tqdm(range(args.max_epochs), ncols=70)
    for epoch_num in iterator:
        model.train()
        for sampled_batch in trainloader:
            image_batch = sampled_batch['image'].cuda(non_blocking=True).float()
            label_batch = sampled_batch['label'].cuda(non_blocking=True).long()
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch)
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = args.ce_weight * loss_ce + args.dice_weight * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            iter_num += 1

            lr = scheduler.get_last_lr()[0]
            writer.add_scalar('info/lr', lr, iter_num)
            writer.add_scalar('info/total_loss', loss.item(), iter_num)
            writer.add_scalar('info/loss_ce', loss_ce.item(), iter_num)
            writer.add_scalar('info/loss_dice', loss_dice.item(), iter_num)
            logging.info('iteration %d : loss : %f, loss_ce: %f, loss_dice: %f', iter_num, loss.item(), loss_ce.item(), loss_dice.item())

            if iter_num % args.visual_interval == 0:
                log_train_visuals(writer, image_batch, label_batch, outputs, iter_num)
            if iter_num >= args.max_iterations:
                stop_training = True
                break

        metrics = evaluate_cbas_pixel_metrics(model, valloader, args.num_classes, args.img_size)
        writer.add_scalar('val/mIoU', metrics['mIoU'], epoch_num + 1)
        writer.add_scalar('val/Overall_Acc', metrics['Overall Acc'], epoch_num + 1)
        writer.add_scalar('val/Mean_Class_Acc', metrics['Mean Class Acc'], epoch_num + 1)
        writer.add_scalar('val/mDice', metrics['mDice'], epoch_num + 1)
        if args.num_classes > 1:
            writer.add_scalar('val/FG_IoU', metrics['IoU'][1], epoch_num + 1)
            writer.add_scalar('val/FG_Dice', metrics['Dice'][1], epoch_num + 1)
        logging.info(
            'epoch %d validation : mIoU : %.6f, Overall Acc : %.6f, Mean Class Acc : %.6f, mDice : %.6f, BG IoU : %.6f, FG IoU : %.6f',
            epoch_num,
            metrics['mIoU'],
            metrics['Overall Acc'],
            metrics['Mean Class Acc'],
            metrics['mDice'],
            metrics['IoU'][0],
            metrics['IoU'][1] if args.num_classes > 1 else 0.0,
        )

        last_model_path = output_dir / 'last_model.pth'
        torch.save(model.state_dict(), last_model_path)
        logging.info('save last model to %s', last_model_path)
        if metrics['mIoU'] > best_miou:
            best_miou = metrics['mIoU']
            best_model_path = output_dir / 'best_model.pth'
            torch.save(model.state_dict(), best_model_path)
            logging.info('save best model to %s with mIoU %.6f', best_model_path, best_miou)

        with (output_dir / 'metrics_latest.json').open('w', encoding='utf-8') as f:
            json.dump(
                {
                    'epoch': epoch_num,
                    'iteration': iter_num,
                    'best_miou': best_miou,
                    'latest_miou': metrics['mIoU'],
                    'overall_acc': metrics['Overall Acc'],
                    'mean_class_acc': metrics['Mean Class Acc'],
                    'mdice': metrics['mDice'],
                    'bg_iou': float(metrics['IoU'][0]),
                    'fg_iou': float(metrics['IoU'][1]) if args.num_classes > 1 else 0.0,
                },
                f,
                indent=2,
            )

        if stop_training or epoch_num >= args.max_epochs - 1:
            final_model_path = output_dir / f'epoch_{epoch_num}.pth'
            torch.save(model.state_dict(), final_model_path)
            logging.info('save model to %s', final_model_path)
            break

    writer.close()
    logging.info('Training Finished! best_mIoU %.6f', best_miou)
    return exp_name, output_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, default='../CBAS')
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--in_channels', type=int, default=3)
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--base_channels', type=int, default=64)
    parser.add_argument('--max_iterations', type=int, default=10000)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--base_lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.001)
    parser.add_argument('--eta_min', type=float, default=0.000001)
    parser.add_argument('--ce_weight', type=float, default=0.5)
    parser.add_argument('--dice_weight', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--visual_interval', type=int, default=20)
    parsed_args = parser.parse_args()
    train(parsed_args)
