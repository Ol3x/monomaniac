# ppdepth_dataset.py
from pathlib import Path

from dataset.dataset_basic import BasicDepthDataset  

class PPDepthDataset(BasicDepthDataset):
    def __init__(
            self,
            ds_path : Path,
            tree_depth : int,
            tree_width : int,
    ):
        super().__init__(ds_path, tree_depth, tree_width)

# smoke test
if __name__ == "__main__":

    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from data_processing.config import TREE_DEPTH, TREE_WIDTH

    tree_depth = TREE_DEPTH
    tree_width = TREE_WIDTH
    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    Hd = 480
    Wd = 640

    dataset = PPDepthDataset(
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
    

    batch_size = 4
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

    for batch_idx, batch in tqdm(enumerate(loader)):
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