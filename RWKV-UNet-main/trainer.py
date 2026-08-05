import argparse
import logging
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import DiceLoss
from torch.nn import functional as F
from torchvision import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR
from utils import test_single_volume

def log_train_visuals(writer, image_batch, label_batch, outputs, iter_num):
    vis_idx = 1 if image_batch.size(0) > 1 else 0
    image = image_batch[vis_idx]
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    writer.add_image('train/Image', image, iter_num)
    prediction = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)
    writer.add_image('train/Prediction', prediction[vis_idx, ...] * 50, iter_num)
    labs = label_batch[vis_idx, ...].unsqueeze(0) * 50
    writer.add_image('train/GroundTruth', labs, iter_num)

def evaluate_cbas_pixel_metrics(model, valloader, num_classes, img_size):
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for sampled_batch in valloader:
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch = image_batch.cuda(non_blocking=True).float()
            label_np = label_batch.numpy().astype(np.int64)
            h, w = image_batch.shape[-2], image_batch.shape[-1]
            if h != img_size or w != img_size:
                image_batch = F.interpolate(image_batch, size=(img_size, img_size), mode='bilinear', align_corners=False)
            outputs = model(image_batch)
            prediction = torch.argmax(outputs, dim=1)
            if h != img_size or w != img_size:
                prediction = F.interpolate(prediction.unsqueeze(1).float(), size=(h, w), mode='nearest').squeeze(1).long()
            pred_np = prediction.cpu().numpy().astype(np.int64)
            mask = (label_np >= 0) & (label_np < num_classes)
            conf += np.bincount(
                num_classes * label_np[mask].reshape(-1) + pred_np[mask].reshape(-1),
                minlength=num_classes ** 2,
            ).reshape(num_classes, num_classes)
    tp = np.diag(conf).astype(np.float64)
    row_sum = conf.sum(axis=1).astype(np.float64)
    col_sum = conf.sum(axis=0).astype(np.float64)
    total = conf.sum().astype(np.float64)
    iou = tp / np.maximum(row_sum + col_sum - tp, 1.0)
    acc = tp / np.maximum(row_sum, 1.0)
    dice = 2 * tp / np.maximum(row_sum + col_sum, 1.0)
    return {
        'confusion_matrix': conf,
        'mIoU': float(iou.mean()),
        'Overall Acc': float(tp.sum() / max(total, 1.0)),
        'Mean Class Acc': float(acc.mean()),
        'mDice': float(dice.mean()),
        'IoU': iou,
        'Acc': acc,
        'Dice': dice,
    }

def trainer_acdc(args, model, snapshot_path):
    from datasets.dataset_acdc import BaseDataSets, RandomGenerator
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations

    db_train = BaseDataSets(base_dir=args.root_path, split="train", transform=transforms.Compose([
        RandomGenerator([args.img_size, args.img_size])]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)
    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True,
                             num_workers=8, pin_memory=True, worker_init_fn=worker_init_fn)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False,
                           num_workers=1)
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=base_lr,weight_decay=0.00015)
    scheduler = CosineAnnealingLR(optimizer, T_max=3*args.max_epochs//4, eta_min=0.000001)
    ce_loss = CrossEntropyLoss(ignore_index=4)
    dice_loss = DiceLoss(num_classes)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))
    logging.info("{} val iterations per epoch".format(len(valloader)))

    iter_num = 0
    best_performance = 0.0
    max_epoch = args.max_epochs
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()
            outputs = model(volume_batch)
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.2 * loss_ce + 0.8 * loss_dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            iter_num = iter_num + 1
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)

            logging.info('iteration %d : loss : %f, loss_ce: %f' % (iter_num, loss.item(), loss_ce.item()))
            if iter_num % 20 == 0:
                log_train_visuals(writer, volume_batch, label_batch, outputs, iter_num)

            if iter_num > 0 and iter_num % 100 == 0:  # 500
                model.eval()
                metric_list = 0.0
                for i_batch, sampled_batch in enumerate(valloader):
                    image, label = sampled_batch["image"], sampled_batch["label"]
                    metric_i = test_single_volume(image, label, model, classes=num_classes,
                                                  patch_size=[args.img_size, args.img_size])
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes - 1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i + 1),
                                      metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i + 1),
                                      metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]

                mean_hd95 = np.mean(metric_list, axis=0)[1]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)
                writer.add_scalar('info/val_mean_hd95', mean_hd95, iter_num)

                if performance > best_performance:
                    best_iteration, best_performance, best_hd95 = iter_num, performance, mean_hd95
                    save_best = os.path.join(snapshot_path, 'best_model.pth')
                    torch.save(model.state_dict(), save_best)
                    logging.info('Best model | iteration %d : mean_dice : %f mean_hd95 : %f' % (
                    iter_num, performance, mean_hd95))

                logging.info('iteration %d : mean_dice : %f mean_hd95 : %f' % (iter_num, performance, mean_hd95))
                model.train()
            scheduler.step()
            if iter_num >= max_iterations:
                break

def trainer_synapse(args, model, snapshot_path):
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    # max_iterations = args.max_iterations
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train",
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.001)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=0)
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_
            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)

            logging.info('iteration %d : loss : %f, loss_ce: %f' % (iter_num, loss.item(), loss_ce.item()))

            if iter_num % 20 == 0:
                log_train_visuals(writer, image_batch, label_batch, outputs, iter_num)
        scheduler.step()
        save_interval = 50  # int(max_epoch/6)
        if epoch_num > int(max_epoch / 2) and (epoch_num + 1) % save_interval == 0:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

        if epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
            iterator.close()
            break

    writer.close()
    return "Training Finished!"

def trainer_cbas(args, model, snapshot_path):
    from datasets.dataset_cbas import CBAS_dataset, RandomGenerator
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    db_train = CBAS_dataset(base_dir=args.root_path, split="train",
                            transform=transforms.Compose(
                                [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    db_val = CBAS_dataset(base_dir=args.root_path, split="test_vol", transform=None)
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.001)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_iterations, eta_min=0.000001)
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_iterations
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    logging.info("{} val iterations per epoch".format(len(valloader)))
    best_miou = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    stop_training = False
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch.long(), softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            iter_num = iter_num + 1
            lr_ = scheduler.get_last_lr()[0]
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)

            logging.info('iteration %d : loss : %f, loss_ce: %f' % (iter_num, loss.item(), loss_ce.item()))

            if iter_num % 20 == 0:
                log_train_visuals(writer, image_batch, label_batch, outputs, iter_num)
            if iter_num >= max_iterations:
                stop_training = True
                break
        metrics = evaluate_cbas_pixel_metrics(model, valloader, num_classes, args.img_size)
        writer.add_scalar('val/mIoU', metrics['mIoU'], epoch_num + 1)
        writer.add_scalar('val/Overall_Acc', metrics['Overall Acc'], epoch_num + 1)
        writer.add_scalar('val/Mean_Class_Acc', metrics['Mean Class Acc'], epoch_num + 1)
        writer.add_scalar('val/mDice', metrics['mDice'], epoch_num + 1)
        if num_classes > 1:
            writer.add_scalar('val/FG_IoU', metrics['IoU'][1], epoch_num + 1)
            writer.add_scalar('val/FG_Dice', metrics['Dice'][1], epoch_num + 1)
        logging.info(
            'epoch %d validation : mIoU : %.6f, Overall Acc : %.6f, Mean Class Acc : %.6f, mDice : %.6f, BG IoU : %.6f, FG IoU : %.6f'
            % (
                epoch_num,
                metrics['mIoU'],
                metrics['Overall Acc'],
                metrics['Mean Class Acc'],
                metrics['mDice'],
                metrics['IoU'][0],
                metrics['IoU'][1] if num_classes > 1 else 0.0,
            )
        )
        last_model_path = os.path.join(snapshot_path, 'last_model.pth')
        torch.save(model.state_dict(), last_model_path)
        logging.info("save last model to {}".format(last_model_path))
        if metrics['mIoU'] > best_miou:
            best_miou = metrics['mIoU']
            best_model_path = os.path.join(snapshot_path, 'best_model.pth')
            torch.save(model.state_dict(), best_model_path)
            logging.info("save best model to {} with mIoU {:.6f}".format(best_model_path, best_miou))
        model.train()

        if stop_training or epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
            iterator.close()
            break

    writer.close()
    return "Training Finished!"
