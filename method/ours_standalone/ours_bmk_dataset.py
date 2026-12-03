# ours_bmk_dataset.py

from pathlib import Path

import numpy as np
import cv2
from torch.utils.data import Dataset    

class OursBmkDataset(Dataset):
    def __init__(
            self,
            ds_path : Path,
            tree_depth : int,
            tree_width : int,
            Hn : int,
            Wn : int,
    ):
        self.ds_path = ds_path
        self.tree_depth = tree_depth
        self.nd_shape = tuple([tree_width for _ in range(tree_depth+1)])
        self.Hn = Hn
        self.Wn = Wn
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

        img_resized = cv2.resize(
            img_orig, 
            (self.Wn, self.Hn),
            interpolation=cv2.INTER_NEAREST,
        )

        rays_resized = cv2.resize(
            rays_orig, 
            (self.Wn, self.Hn),
            interpolation=cv2.INTER_LINEAR,
        )
        rays_resized /= np.linalg.norm(rays_resized, axis=-1, keepdims=True)

        return (
            img_orig,      # (Hd,Wd,3)
            e_depth_orig,  # (Hd,Wd)
            rays_orig,     # (Hd,Wd,3)
            valid,         # (Hd,Wd)
            img_resized.transpose(2,0,1),   # (3,Hn,Wn)
            rays_resized.transpose(2,0,1),  # (3,Hn,Wn)
        )

# smoke test
if __name__ == "__main__":

    from data_processing.config import TREE_DEPTH, TREE_WIDTH

    tree_depth = TREE_DEPTH
    tree_width = TREE_WIDTH
    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    Hd = 480
    Wd = 640
    
    Hn = 768
    Wn = 1024

    dataset = OursBmkDataset(
        ds_path=ds_path,
        tree_depth=tree_depth,
        tree_width=tree_width,
        Hn=Hn,
        Wn=Wn,
    )

    idx = 0
    (
        img_orig, 
        e_depth_orig, 
        rays_orig, 
        valid,
        img_resized,
        rays_resized,
    ) = dataset[idx]

    assert img_orig.shape == (Hd,Wd,3)
    assert e_depth_orig.shape == (Hd,Wd)
    assert rays_orig.shape == (Hd,Wd,3)
    assert valid.shape == (Hd,Wd)
    assert img_resized.shape == (3,Hn,Wn)
    assert rays_resized.shape == (3,Hn,Wn)
    
    print("Smoke test passed")