import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
from scipy.spatial.distance import directed_hausdorff
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_DIR.parent
RWKV_MAIN_DIR = PROJECT_DIR.parent / 'RWKV-UNet-main'
DINOV3_DIR = PROJECT_DIR.parent / 'dinov3'
for path in [CURRENT_DIR, PROJECT_DIR, RWKV_MAIN_DIR, DINOV3_DIR]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
os.chdir(PROJECT_DIR)

from compare_experiments.datasets.dataset_cbas_compare import CBASCompareDataset, RandomGenerator
from compare_experiments.models.build_compare_model import build_compare_model
from utils import DiceLoss


def poly_lr(base_lr, current_iter, max_iter, power=0.9):
    return base_lr * (1.0 - float(current_iter) / float(max_iter)) ** power


def fast_binary_metrics(pred, label):
    pred = pred.astype(bool)
    label = label.astype(bool)
    tp = np.logical_and(pred, label).sum()
    fp = np.logical_and(pred, np.logical_not(label)).sum()
    fn = np.logical_and(np.logical_not(pred), label).sum()
    tn = np.logical_and(np.logical_not(pred), np.logical_not(label)).sum()
    fg_iou = tp / (tp + fp + fn + 1e-10)
    bg_iou = tn / (tn + fp + fn + 1e-10)
    fg_dice = 2 * tp / (2 * tp + fp + fn + 1e-10)
    bg_dice = 2 * tn / (2 * tn + fp + fn + 1e-10)
    overall_acc = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    fg_acc = tp / (tp + fn + 1e-10)
    bg_acc = tn / (tn + fp + 1e-10)
    return {
        'fg_iou': fg_iou,
        'bg_iou': bg_iou,
        'miou': (fg_iou + bg_iou) / 2,
        'fg_dice': fg_dice,
        'bg_dice': bg_dice,
        'mdice': (fg_dice + bg_dice) / 2,
        'overall_acc': overall_acc,
        'mean_class_acc': (fg_acc + bg_acc) / 2,
    }


def evaluate(model, val_loader, num_classes):
    model.eval()
    totals = {key: 0.0 for key in ['fg_iou', 'bg_iou', 'miou', 'fg_dice', 'bg_dice', 'mdice', 'overall_acc', 'mean_class_acc']}
    with torch.no_grad():
        for sample in tqdm(val_loader, desc='Validation', leave=False):
            image = sample['image'].cuda(non_blocking=True)
            label = sample['label'].cuda(non_blocking=True)
            logits = model(image)
            pred = torch.argmax(torch.softmax(logits, dim=1), dim=1)
            pred_np = pred.cpu().numpy()
            label_np = label.cpu().numpy()
            for batch_idx in range(pred_np.shape[0]):
                metrics = fast_binary_metrics(pred_np[batch_idx], label_np[batch_idx])
                for key, value in metrics.items():
                    totals[key] += value
    count = len(val_loader.dataset)
    return {key: value / count for key, value in totals.items()}


def worker_init_fn(worker_id):
    random.seed(1234 + worker_id)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, default='../CBAS')
    parser.add_argument('--dataset', type=str, default='CBAS')
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--in_channels', type=int, default=3)
    parser.add_argument('--max_epochs', type=int, default=60)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--base_lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--poly_power', type=float, default=0.9)
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--dino_arch', type=str, default='tiny', choices=['tiny', 'small', 'base', 'large'])
    parser.add_argument('--model_variant', type=str, default='traditional_unet')
    parser.add_argument('--unet_base_channels', type=int, default=64)
    parser.add_argument('--dino_pretrained', type=int, default=1)
    parser.add_argument('--dino_weights', type=str, default=None)
    parser.add_argument('--freeze_dino', type=int, default=1)
    parser.add_argument('--rwkv_pretrained_path', type=str, default=None)
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--save_interval', type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    args.dino_pretrained = bool(args.dino_pretrained)
    args.freeze_dino = bool(args.freeze_dino)

    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    timestamp = time.strftime('%Y%m%d_%H%M%S')
    experiment_name = args.experiment_name or f'{args.dataset}_{args.model_variant}_adam_polyLR_ep{args.max_epochs}_bs{args.batch_size}_lr{args.base_lr}_wd{args.weight_decay}_{timestamp}'
    output_dir = CURRENT_DIR / 'outputs' / experiment_name
    log_dir = CURRENT_DIR / 'logs'
    result_dir = CURRENT_DIR / 'results'
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f'{experiment_name}.log'
    logging.basicConfig(
        filename=str(log_file),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    train_dataset = CBASCompareDataset(
        base_dir=args.root_path,
        split='train',
        transform=transforms.Compose([RandomGenerator(output_size=[args.img_size, args.img_size])]),
    )
    val_dataset = CBASCompareDataset(base_dir=args.root_path, split='test')
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size * args.n_gpu,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = build_compare_model(args).cuda()
    if args.n_gpu > 1:
        model = nn.DataParallel(model)

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.base_lr, weight_decay=args.weight_decay)

    iter_num = 0
    max_iterations = args.max_epochs * len(train_loader)
    best_miou = -1.0
    best_epoch = -1
    logging.info(f'{len(train_loader)} iterations per epoch. {max_iterations} max iterations.')
    logging.info(f'output_dir: {output_dir}')

    iterator = tqdm(range(args.max_epochs), ncols=70)
    for epoch_num in iterator:
        model.train()
        for sampled_batch in train_loader:
            image_batch = sampled_batch['image'].cuda(non_blocking=True)
            label_batch = sampled_batch['label'].cuda(non_blocking=True).long()
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch)
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            iter_num += 1
            lr_ = poly_lr(args.base_lr, iter_num, max_iterations, args.poly_power)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            logging.info(f'iteration {iter_num}: loss={loss.item():.6f}, loss_ce={loss_ce.item():.6f}, loss_dice={loss_dice.item():.6f}, lr={lr_:.8f}')

        metrics = evaluate(model, val_loader, args.num_classes)
        logging.info(
            'epoch %d validation: mIoU=%.6f, Overall Acc=%.6f, Mean Class Acc=%.6f, mDice=%.6f, BG IoU=%.6f, FG IoU=%.6f'
            % (
                epoch_num,
                metrics['miou'],
                metrics['overall_acc'],
                metrics['mean_class_acc'],
                metrics['mdice'],
                metrics['bg_iou'],
                metrics['fg_iou'],
            )
        )

        last_path = output_dir / 'last_model.pth'
        torch.save(model.state_dict(), last_path)
        if metrics['miou'] > best_miou:
            best_miou = metrics['miou']
            best_epoch = epoch_num
            best_path = output_dir / 'best_model.pth'
            torch.save(model.state_dict(), best_path)
            logging.info(f'save best model to {best_path} with mIoU {best_miou:.6f}')

        if (epoch_num + 1) % args.save_interval == 0 or epoch_num == args.max_epochs - 1:
            epoch_path = output_dir / f'epoch_{epoch_num}.pth'
            torch.save(model.state_dict(), epoch_path)
            logging.info(f'save model to {epoch_path}')

    result_file = result_dir / f'{experiment_name}_summary.txt'
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f'experiment_name: {experiment_name}\n')
        f.write(f'best_epoch: {best_epoch}\n')
        f.write(f'best_miou: {best_miou:.6f}\n')
        f.write(f'output_dir: {output_dir}\n')
        f.write(f'log_file: {log_file}\n')
    logging.info(f'training finished. best_epoch={best_epoch}, best_miou={best_miou:.6f}')
    logging.info(f'summary saved to {result_file}')


if __name__ == '__main__':
    main()
