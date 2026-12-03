# mda_config.py
from external_repos.repo_paths import MDA_ROOT

from data_processing.config import (
    TREE_DEPTH,
    TREE_WIDTH,
    SHARD_SIZE,
)

global_batch_size = 4
num_workers       = 2
prefetch_factor   = None

mda_repo_dir = MDA_ROOT
model_name   = "mda_mog_sky_l2"
use_sky_mask = True

tree_depth = TREE_DEPTH
tree_width = TREE_WIDTH
shard_size = SHARD_SIZE