# ppdepth_config.py
from external_repos.repo_paths import PPD_ROOT

from data_processing.config import (
    TREE_DEPTH, 
    TREE_WIDTH, 
    SHARD_SIZE, 
)

global_batch_size   = 4
num_workers         = 2
prefetch_factor     = None
P                   = 16
ppdepth_repo_dir    = PPD_ROOT
ckpt_path           = "checkpoints/ppd_with_moge2.pt"
moge2_ckpt_path     = "checkpoints/moge2.pt"
semantics_ckpt_path = moge2_ckpt_path
tree_depth          = TREE_DEPTH
tree_width          = TREE_WIDTH
shard_size          = SHARD_SIZE
use_ransac_with_moge_to_get_metric_depth = False