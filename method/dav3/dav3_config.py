# dav3_config.py

from external_repos.repo_paths import DA3_ROOT

from data_processing.config import (
    TREE_DEPTH,
    TREE_WIDTH,
)

dav3_repo_dir = DA3_ROOT

model_dir = (
    dav3_repo_dir
    / "checkpoints"
    / "DA3-LARGE-1.1"
)

process_res = 504

tree_depth = TREE_DEPTH
tree_width = TREE_WIDTH

global_batch_size = 1
num_workers = 2