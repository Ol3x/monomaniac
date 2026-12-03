# depth_pro_config.py
from external_repos.repo_paths import DEPTH_PRO_ROOT

from data_processing.config import (
    TREE_DEPTH, 
    TREE_WIDTH, 
    SHARD_SIZE, 
)

global_batch_size   = 2
num_workers         = 0
prefetch_factor     = None
P                   = 16
depth_pro_repo_dir  = DEPTH_PRO_ROOT
tree_depth          = TREE_DEPTH
tree_width          = TREE_WIDTH
shard_size          = SHARD_SIZE