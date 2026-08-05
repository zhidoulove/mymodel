from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
RWKV_ROOT = WORKSPACE_ROOT / "RWKV-UNet-main"
DINOV3_ROOT = WORKSPACE_ROOT / "dinov3-main 2"


def ensure_project_paths():
    ordered_paths = [str(RWKV_ROOT), str(DINOV3_ROOT)]
    for path in reversed(ordered_paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    return RWKV_ROOT, DINOV3_ROOT


def build_snapshot_path(args, dataset_name):
    exp = f"rwkvdinocnx_{args.dino_arch}_{dataset_name}{args.img_size}"
    snapshot_path = f"./outputs/{exp}/exp1"
    if args.is_pretrain:
        snapshot_path = snapshot_path + "_pretrain"
    if args.max_iterations != 30000:
        snapshot_path = snapshot_path + "_" + str(args.max_iterations)[0:2] + "k"
    if args.max_epochs != 30:
        snapshot_path = snapshot_path + "_epo" + str(args.max_epochs)
    snapshot_path = snapshot_path + "_bs" + str(args.batch_size)
    if args.base_lr != 0.01:
        snapshot_path = snapshot_path + "_lr" + str(args.base_lr)
    snapshot_path = snapshot_path + "_" + str(args.img_size)
    snapshot_path = snapshot_path + ("_fzdino" if args.freeze_dino else "_ftdino")
    snapshot_path = snapshot_path + ("_dinopt" if args.dino_pretrained else "_dinorand")
    model_variant = getattr(args, "model_variant", "hybrid_rwkv")
    if model_variant != "hybrid_rwkv":
        snapshot_path = snapshot_path + "_" + model_variant
    if args.seed != 1234:
        snapshot_path = snapshot_path + "_s" + str(args.seed)
    return exp, snapshot_path


ensure_project_paths()
