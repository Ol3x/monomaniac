# dav2_config.py

from pathlib import Path
from external_repos.repo_paths import DA2_ROOT

from data_processing.config import (
    TREE_DEPTH,
    TREE_WIDTH,
    SHARD_SIZE,
)

global_batch_size = 4
num_workers       = 2
prefetch_factor   = None

repo_dir  = DA2_ROOT
ckpt_path = Path("checkpoints/depth_anything_v2_vitl.pth")
encoder   = "vitl"

tree_depth = TREE_DEPTH
tree_width = TREE_WIDTH
shard_size = SHARD_SIZE