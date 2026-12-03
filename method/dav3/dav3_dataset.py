# dav3_dataset.py

from pathlib import Path

from dataset.dataset_basic import BasicDepthDataset


class DAV3Dataset(BasicDepthDataset):
    def __init__(
            self,
            ds_path : Path,
            tree_depth : int,
            tree_width : int,
    ):
        super().__init__(
            ds_path,
            tree_depth,
            tree_width,
        )