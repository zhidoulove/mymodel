import argparse
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

from paths import build_snapshot_path, ensure_project_paths

ensure_project_paths()

from datasets.dataset_cbas import CBAS_dataset
from datasets.dataset_synapse import Synapse_dataset
from rwkv_unet_dinov3_convnext import build_segmentation_model
from utils import test_single_volume

try:
    from datasets.dataset_acdc import BaseDataSets as ACDC_dataset
except Exception:
    ACDC_dataset = None


parser = argparse.ArgumentParser()
parser.add_argument('--volume_path', type=str, default=None)
parser.add_argument('--dataset', type=str, default='CBAS')
parser.add_argument('--num_classes', type=int, default=None)
parser.add_argument('--list_dir', type=str, default=None)
parser.add_argument('--in_channels', type=int, default=None)
parser.add_argument('--max_iterations', type=int, default=10000)
parser.add_argument('--max_epochs', type=int, default=100)
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--img_size', type=int, default=512)
parser.add_argument('--is_savenii', action='store_true')
parser.add_argument('--test_save_dir', type=str, default='../predictions')
parser.add_argument('--deterministic', type=int, default=1)
parser.add_argument('--base_lr', type=float, default=0.001)
parser.add_argument('--seed', type=int, default=1234)
parser.add_argument('--path_specific', type=str, default=None)
parser.add_argument('--dino_arch', type=str, default='tiny', choices=['tiny', 'small', 'base', 'large'])
parser.add_argument('--model_variant', type=str, default='hybrid_rwkv', choices=['hybrid_rwkv', 'full_dino_glsp', 'hybrid_psaa_skip', 'hybrid_psaa_ccmse_skip', 'hybrid_psaa_ccmse_only_skip', 'hybrid_dgpsaa_skip', 'hybrid_psaa_ckconv_d123_skip', 'hybrid_psaa_pconv_parallel_skip', 'hybrid_psaa_skip_edgeflow_decoder', 'hybrid_psaa_skip_dac_decoder', 'hybrid_psaa_skip_decoder_dssa', 'hybrid_psaa_skip_decoder_dssa_full', 'full_dino_glsp_psaa_skip', 'full_dino_glsp_ssfrm_skip'])
parser.add_argument('--dino_pretrained', type=int, default=1)
parser.add_argument('--dino_weights', type=str, default=None)
parser.add_argument('--freeze_dino', type=int, default=1)
parser.add_argument('--rwkv_pretrained_path', type=str, default=None)
args = parser.parse_args()


def inference(args, model, test_save_path=None):
    db_test = args.Dataset(base_dir=args.volume_path, split='test_vol', list_dir=args.list_dir)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info(f"{len(testloader)} test iterations per epoch")
    model.eval()
    metric_list = 0.0
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        image, label, case_name = sampled_batch['image'], sampled_batch['label'], sampled_batch['case_name'][0]
        metric_i = test_single_volume(
            image,
            label,
            model,
            classes=args.num_classes,
            patch_size=[args.img_size, args.img_size],
            test_save_path=test_save_path,
            case=case_name,
            z_spacing=args.z_spacing,
        )
        metric_list += np.array(metric_i)
        logging.info(
            'idx %d case %s mean_dice %f mean_hd95 %f'
            % (i_batch, case_name, np.mean(metric_i, axis=0)[0], np.mean(metric_i, axis=0)[1])
        )
    metric_list = metric_list / len(db_test)
    for i in range(1, args.num_classes):
        logging.info('Mean class %d mean_dice %f mean_hd95 %f' % (i, metric_list[i - 1][0], metric_list[i - 1][1]))
    performance = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    logging.info('Testing performance in best val model: mean_dice : %f mean_hd95 : %f' % (performance, mean_hd95))
    return 'Testing Finished!'


if __name__ == '__main__':
    args.dino_pretrained = bool(args.dino_pretrained)
    args.freeze_dino = bool(args.freeze_dino)
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_config = {
        'ACDC': {
            'Dataset': ACDC_dataset,
            'volume_path': './data/ACDC',
            'list_dir': None,
            'num_classes': 4,
            'in_channels': 1,
            'z_spacing': 5,
        },
        'Synapse': {
            'Dataset': Synapse_dataset,
            'volume_path': './data/Synapse/test_vol_h5',
            'list_dir': './lists/lists_Synapse',
            'num_classes': 9,
            'in_channels': 1,
            'z_spacing': 1,
        },
        'CBAS': {
            'Dataset': CBAS_dataset,
            'volume_path': '../CBAS',
            'list_dir': None,
            'num_classes': 2,
            'in_channels': 3,
            'z_spacing': 1,
        },
    }

    dataset_name = args.dataset
    args.num_classes = dataset_config[dataset_name]['num_classes'] if args.num_classes is None else args.num_classes
    args.volume_path = dataset_config[dataset_name]['volume_path'] if args.volume_path is None else args.volume_path
    args.Dataset = dataset_config[dataset_name]['Dataset']
    args.list_dir = dataset_config[dataset_name]['list_dir'] if args.list_dir is None else args.list_dir
    args.in_channels = dataset_config[dataset_name]['in_channels'] if args.in_channels is None else args.in_channels
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    args.is_pretrain = True

    args.exp, snapshot_path = build_snapshot_path(args, dataset_name)
    snapshot = os.path.join(snapshot_path, 'best_model.pth')
    if not os.path.exists(snapshot):
        snapshot = snapshot.replace('best_model', 'epoch_' + str(args.max_epochs - 1))
    if args.path_specific is not None:
        snapshot = args.path_specific

    net = build_segmentation_model(
        model_variant=args.model_variant,
        in_channels=args.in_channels,
        img_size=args.img_size,
        num_classes=args.num_classes,
        dino_arch=args.dino_arch,
        dino_pretrained=args.dino_pretrained,
        dino_weights=args.dino_weights,
        freeze_dino=args.freeze_dino,
        rwkv_pretrained_path=args.rwkv_pretrained_path,
    ).cuda()
    net.load_state_dict(torch.load(snapshot, map_location='cpu'), strict=False)
    snapshot_name = snapshot_path.split('/')[-1]

    log_folder = './test_log/test_log_' + args.exp
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(
        filename=log_folder + '/' + snapshot_name + '.txt',
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(snapshot_name)

    if args.is_savenii:
        args.test_save_dir = './predictions'
        test_save_path = os.path.join(args.test_save_dir, args.exp, snapshot_name)
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    inference(args, net, test_save_path)
