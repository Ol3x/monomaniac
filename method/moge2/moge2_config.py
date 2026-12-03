# moge2_config.py

from external_repos.repo_paths import MOGE_ROOT

from data_processing.config import (
    TREE_DEPTH,
    TREE_WIDTH,
    SHARD_SIZE,
)

global_batch_size = 4
num_workers       = 2
prefetch_factor   = None

moge2_repo_dir = MOGE_ROOT
ckpt_path      = "checkpoints/moge2.pt"

resolution_level = 9
num_tokens       = None
use_fp16         = True

tree_depth = TREE_DEPTH
tree_width = TREE_WIDTH
shard_size = SHARD_SIZE