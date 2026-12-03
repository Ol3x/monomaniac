# ours_enhancer_config.py
from external_repos.repo_paths import DEPTH_PRO_ROOT, DA3_ROOT, MOGE_ROOT

depth_pro_repo_dir = DEPTH_PRO_ROOT

dav3_repo_dir = DA3_ROOT

dav3_model_dir = (
    dav3_repo_dir
    / "checkpoints"
    / "DA3-LARGE-1.1"
)

moge2_repo_dir = MOGE_ROOT

moge2_ckpt_path = "checkpoints/moge2.pt"
batch_size = 2
num_workers = 2
use_torch_compile = True