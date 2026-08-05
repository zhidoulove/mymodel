import argparse
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from paths import build_snapshot_path, ensure_project_paths

ensure_project_paths()

from rwkv_unet_dinov3_convnext import build_segmentation_model
from trainer import trainer_acdc, trainer_cbas, trainer_synapse


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default=None)
parser.add_argument('--dataset', type=str, default='CBAS')
parser.add_argument('--list_dir', type=str, default=None)
parser.add_argument('--num_classes', type=int, default=None)
parser.add_argument('--in_channels', type=int, default=None)
parser.add_argument('--max_iterations', type=int, default=10000)
parser.add_argument('--max_epochs', type=int, default=100)
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--n_gpu', type=int, default=1)
parser.add_argument('--deterministic', type=int, default=1)
parser.add_argument('--base_lr', type=float, default=0.001)
parser.add_argument('--img_size', type=int, default=512)
parser.add_argument('--seed', type=int, default=1234)
parser.add_argument('--dino_arch', type=str, default='tiny', choices=['tiny', 'small', 'base', 'large'])
parser.add_argument('--model_variant', type=str, default='hybrid_rwkv', choices=['hybrid_rwkv', 'full_dino_glsp', 'hybrid_psaa_skip', 'hybrid_psaa_ccmse_skip', 'hybrid_psaa_ccmse_only_skip', 'hybrid_dgpsaa_skip', 'hybrid_psaa_ckconv_d123_skip', 'hybrid_psaa_pconv_parallel_skip', 'hybrid_psaa_skip_edgeflow_decoder', 'hybrid_psaa_skip_dac_decoder', 'hybrid_psaa_skip_decoder_dssa', 'hybrid_psaa_skip_decoder_dssa_full', 'full_dino_glsp_psaa_skip', 'full_dino_glsp_ssfrm_skip'])
parser.add_argument('--dino_pretrained', type=int, default=1)
parser.add_argument('--dino_weights', type=str, default=None)
parser.add_argument('--freeze_dino', type=int, default=1)
parser.add_argument('--rwkv_pretrained_path', type=str, default=None)
parser.add_argument('--resume_path', type=str, default=None)
args = parser.parse_args()


if __name__ == "__main__":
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

    dataset_name = args.dataset
    dataset_config = {
        'ACDC': {
            'root_path': './data/ACDC',
            'list_dir': None,
            'num_classes': 4,
            'in_channels': 1,
        },
        'Synapse': {
            'root_path': './data/Synapse/train_npz',
            'list_dir': './lists/lists_Synapse',
            'num_classes': 9,
            'in_channels': 1,
        },
        'CBAS': {
            'root_path': '../CBAS',
            'list_dir': None,
            'num_classes': 2,
            'in_channels': 3,
        },
        'EU_BA': {
            'root_path': '../EU_BA',
            'list_dir': None,
            'num_classes': 2,
            'in_channels': 3,
        },
    }
    args.num_classes = dataset_config[dataset_name]['num_classes'] if args.num_classes is None else args.num_classes
    args.root_path = dataset_config[dataset_name]['root_path'] if args.root_path is None else args.root_path
    args.list_dir = dataset_config[dataset_name]['list_dir'] if args.list_dir is None else args.list_dir
    args.in_channels = dataset_config[dataset_name]['in_channels'] if args.in_channels is None else args.in_channels
    args.is_pretrain = True
    args.exp, snapshot_path = build_snapshot_path(args, dataset_name)

    os.makedirs(snapshot_path, exist_ok=True)
    if args.rwkv_pretrained_path is not None and not os.path.isfile(args.rwkv_pretrained_path):
        print(f"rwkv checkpoint not found, training without rwkv initialization: {args.rwkv_pretrained_path}")
        args.rwkv_pretrained_path = None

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
    ).to('cuda')
    if args.resume_path is not None:
        if not os.path.isfile(args.resume_path):
            raise FileNotFoundError(f"resume checkpoint not found: {args.resume_path}")
        net.load_state_dict(torch.load(args.resume_path, map_location='cpu'), strict=False)
        print(f"resumed model weights from {args.resume_path}")

    trainer = {'Synapse': trainer_synapse, 'ACDC': trainer_acdc, 'CBAS': trainer_cbas, 'EU_BA': trainer_cbas}
    trainer[dataset_name](args, net, snapshot_path)
