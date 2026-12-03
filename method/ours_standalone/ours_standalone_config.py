# ours_standalone_config.py
import os
import time
from pathlib import Path
from external_repos.repo_paths import DINOV3_ROOT, DA3_ROOT

from data_processing.config import (
    TREE_DEPTH, 
    TREE_WIDTH, 
    SHARD_SIZE, 
    processed_paths,
    MIN_E_DEPTH,
    MAX_E_DEPTH,
    MAX_COMPONENTS,
    hypersim_name,
)

use_ddp = False
use_torch_compile = True

train_splits_paths = [
    processed_paths["mixed"]["train"],
]

eval_splits_paths = [
    processed_paths[hypersim_name]["test"],
]


backbone = "dinov3_vith16plus" #"dav3_vitl14"

backbones = {
    "dinov3_vits16": {
        "D": 384,
        "P": 16,
        "Hn" : 768,
        "Wn" : 1024,
        "ckpt_path": "checkpoints/dinov3_vits16.pth",
    },
    "dinov3_vits16plus": {
        "D": 384,
        "P": 16,
        "Hn" : 768,
        "Wn" : 1024,
        "ckpt_path": "checkpoints/dinov3_vits16plus.pth",
    },
    "dinov3_vitb16": {
        "D": 768,
        "P": 16,
        "Hn" : 768,
        "Wn" : 1024,
        "ckpt_path": "checkpoints/dinov3_vitb16.pth",
    },
    "dinov3_vitl16": {
        "D": 1024,
        "P": 16,
        "Hn" : 768,
        "Wn" : 1024,
        "ckpt_path": "checkpoints/dinov3_vitl16.pth",
    },
    "dinov3_vitl16plus": {
        "D": 1024,
        "P": 16,
        "Hn" : 768,
        "Wn" : 1024,
        "ckpt_path": "checkpoints/dinov3_vitl16plus.pth",
    },
    "dinov3_vith16plus": {
        "D": 1280,
        "P": 16,
        "Hn" : 768,
        "Wn" : 1024,
        "ckpt_path": "checkpoints/dinov3_vith16plus.pth",
    },
    "dinov3_vit7b16": {
        "D": 4096,
        "P": 16,
        "Hn" : 768,
        "Wn" : 1024,
        "ckpt_path": "checkpoints/dinov3_vit7b16.pth",
    },
    "dav3_vitl14": {
        "D": 2048,
        "P": 14,
        "Hn" : 756,
        "Wn" : 1008,
        "model_dir": str(DA3_ROOT / "checkpoints" / "DA3-LARGE-1.1"),
    },
}

D  = backbones[backbone]["D"]
P  = backbones[backbone]["P"]
Hn = backbones[backbone]["Hn"]
Wn = backbones[backbone]["Wn"]

K  = MAX_COMPONENTS
frozen_vit = False
min_e_depth = MIN_E_DEPTH
max_e_depth = MAX_E_DEPTH
enable_logging = True
logs_dir = Path("logs_pain")
method_name = "monomaniac_reproduce_h100_train_on_rtx5090"
timestamp = time.strftime("%Y%m%d_%H%M%S")
version = f"{method_name}_{timestamp}"
run_log_dir = logs_dir / version
precision = "bf16" # ["fp16", "bf16"]
channels_last = True

dino_repo_dir = str(DINOV3_ROOT)
dav3_repo_dir = str(DA3_ROOT)

dino_ckpt_path = (
    backbones[backbone]["ckpt_path"]
    if backbone.startswith("dinov3_")
    else None
)

dav3_model_dir = (
    backbones[backbone]["model_dir"]
    if backbone.startswith("dav3_")
    else None
)

tree_depth = TREE_DEPTH
tree_width = TREE_WIDTH
shard_size = SHARD_SIZE
train_shuffle = True
eval_shuffle  = False
global_batch_size = 1
accumulation_steps = 128 #64
world_size = int(os.environ.get("WORLD_SIZE",1))
num_workers = 2
prefetch_factor = None

# train settings
use_ema  = True
ema_beta = 0.999
ema_epoch_start = 5
ema_epoch_end = 10
train_init_ckpt_path = None
ckpt_to_save = "all"
max_epochs = 20
base_lr = 0.0003
warmup_steps = 100
weight_decay = 0.01

# inference settings

inference_ckpt_path = "checkpoints/oursh16plus_bs_128_09_epochs_no_ema.pt" # "checkpoints/oursh16plus_bs_64_07_epochs.pt"