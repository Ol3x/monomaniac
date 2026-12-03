# dataset_basic.py
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset    

class BasicDepthDataset(Dataset):
    def __init__(
            self,
            ds_path : Path,
            tree_depth : int,
            tree_width : int,
    ):
        self.ds_path = ds_path
        self.tree_depth = tree_depth
        self.nd_shape = tuple([tree_width for _ in range(tree_depth+1)])
        self.files = self._get_files()

    def _get_files(self):
            files_path = self.ds_path / "files"

            last_parent_dir_path = files_path
            for _ in range(self.tree_depth):
                last_parent_dir_path = sorted(
                    [
                        p for p in last_parent_dir_path.iterdir()
                        if p.is_dir()
                    ]
                )[-1]
            last_file_path = sorted(
                [
                    p for p in last_parent_dir_path.iterdir()
                    if p.suffix == ".npz"
                ]
            )[-1]

            dir_ids = [
                int(idx) for idx 
                in last_file_path.relative_to(files_path).parent.parts
            ] + [int(last_file_path.stem)]

            last_idx_nd = tuple(dir_ids)

            last_idx_1d = np.ravel_multi_index(last_idx_nd, self.nd_shape)

            all_nd = np.array(
                np.unravel_index(np.arange(last_idx_1d+1), self.nd_shape)
            ).T

            return [
                (
                    files_path.joinpath(*(f"{x:02d}" for x in t)) 
                ).with_suffix(".npz")
                for t in all_nd
            ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with np.load(self.files[idx]) as data:
            img_orig = data["img"]
            e_depth_orig = data["e_depth"]
            rays_orig = data["rays"]
            valid = data["valid"]

        return (
            img_orig.transpose(2,0,1), # (3,Hd,Wd)
            e_depth_orig,              # (Hd,Wd)
            rays_orig,                 # (Hd,Wd,3)
            valid,                     # (Hd,Wd)
        )

# smoke test
if __name__ == "__main__":

    from torch.utils.data import DataLoader

    from data_processing.config import TREE_DEPTH, TREE_WIDTH

    tree_depth = TREE_DEPTH
    tree_width = TREE_WIDTH
    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    Hd = 480
    Wd = 640

    dataset = BasicDepthDataset(
        ds_path=ds_path,
        tree_depth=tree_depth,
        tree_width=tree_width,
    )

    idx = 0
    (
        img_orig, 
        e_depth_orig, 
        rays_orig, 
        valid,
    ) = dataset[idx]

    assert img_orig.shape     == (3,Hd,Wd)
    assert e_depth_orig.shape == (Hd,Wd)
    assert rays_orig.shape    == (Hd,Wd,3)
    assert valid.shape        == (Hd,Wd)
    

    batch_size = 2
    num_workers = 2

    loader = DataLoader(
            dataset = dataset,
            batch_size = batch_size,
            num_workers = num_workers,
            pin_memory = True,
            drop_last = False,
            prefetch_factor = None,
            shuffle=False,
    )

    last_batch = len(loader) - 1

    for batch_idx, batch in enumerate(loader):
        if batch_idx == last_batch:
            (
                img_orig, 
                e_depth_orig, 
                rays_orig, 
                valid,
            ) = batch

            print(f"img_orig.shape : {img_orig.shape}")
            print(f"e_depth_orig.shape : {e_depth_orig.shape}")
            print(f"rays_orig.shape : {rays_orig.shape}")
            print(f"valid.shape : {valid.shape}")


    print("Smoke test passed")