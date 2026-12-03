# dataset_wds.py

import io
from pathlib import Path

import torch
import numpy as np
import webdataset as wds

from dataset.augmentations import augment_photometric

class DatasetBuilder:
    def __init__(
            self,
            return_mode       : str,
            splits_paths      : list[Path],
            global_batch_size : int,
            world_size        : int,
            num_workers       : int,
            prefetch_factor   : int,
            tree_depth        : int,
            tree_width        : int,
            shard_size        : int,
            shuffle           : bool,
            mode              : str,
    ):
        assert return_mode in [
            "patch_inst_train_data", 
            "pixel_inst_train_data", 
            "pixel_and_patch_inst_train_data",
            "basic_depth_head_train_data",
            "all",
        ]
        assert global_batch_size % world_size == 0

        assert mode in ["train", "eval"]

        self.return_mode        = return_mode
        self.global_batch_size  = global_batch_size
        self.splits_paths       = splits_paths
        self.world_size         = world_size
        self.process_batch_size = self.global_batch_size // self.world_size
        self.num_workers        = num_workers
        self.prefetch_factor    = prefetch_factor
        self.tree_depth         = tree_depth
        self.tree_width         = tree_width
        self.shard_size         = shard_size
        self.nd_shape           = tuple([tree_width for _ in range(tree_depth)])
        self.shuffle            = shuffle
        self.mode               = mode

    def decode_npz(self, sample):
        t = torch.from_numpy
        with np.load(io.BytesIO(sample["npz"]), allow_pickle=False) as data:
            if self.return_mode == "patch_inst_train_data":
                    return (
                        t(data["img"]).permute(2,0,1),
                        t(data["topk_anchors"]),
                        t(data["topk_anchor_e_depth"]).permute(2,0,1),
                        t(data["num_inst"]).long(),
                        t(data["horiz"]).long(),
                        t(data["verti"]).long(),
                    )
            elif self.return_mode == "pixel_inst_train_data":
                return (
                    t(data["img"]).permute(2,0,1),
                    t(data["num_inst"]).long(),
                    t(data["pixel_inst"]).long(),
                    t(data["pixel_shift"]),
                )
            # currently not used :
            elif self.return_mode == "pixel_and_patch_inst_train_data":
                return (
                    t(data["img"]).permute(2,0,1),
                    t(data["topk_anchors"]),
                    t(data["topk_anchor_e_depth"]).permute(2,0,1),
                    t(data["num_inst"]).long(),
                    t(data["pixel_inst"]).long(),
                    t(data["pixel_shift"]),
                    t(data["horiz"]).long(),
                    t(data["verti"]).long(),
                )
            elif self.return_mode == "basic_depth_head_train_data":
                return (
                    t(data["img"]).permute(2,0,1),
                    t(data["ray_dir"]).permute(2,0,1),
                    t(data["e_depth"]),
                )
            elif self.return_mode == "all":
                return (
                    t(data["img"]).permute(2,0,1),
                    t(data["ray_dir"]).permute(2,0,1),
                    t(data["e_depth"]),
                    t(data["topk_anchors"]),
                    t(data["topk_anchor_e_depth"]).permute(2,0,1),
                    t(data["num_inst"]).long(),
                    t(data["pixel_inst"]).long(),
                    t(data["pixel_shift"]),
                    t(data["horiz"]).long(),
                    t(data["verti"]).long(),
                )

    def augment_sample(self, sample):
        img = augment_photometric(sample[0])

        return (img, *sample[1:])

    def build_wds(self):

        full_paths = []

        for split_path in self.splits_paths:
            files_path = split_path / "files"

            last_parent_dir_path = files_path
            for _ in range(self.tree_depth -1):
                last_parent_dir_path = sorted(
                    [
                        p for p in last_parent_dir_path.iterdir()
                        if p.is_dir()
                    ]
                )[-1]
            last_shard_path = sorted(
                [
                    p for p in last_parent_dir_path.iterdir()
                    if p.suffix == ".tar"
                ]
            )[-1]

            dir_ids = [
                int(idx) for idx 
                in last_shard_path.relative_to(files_path).parent.parts
            ] + [int(last_shard_path.stem)]

            last_idx_nd = tuple(dir_ids)

            last_idx_1d = np.ravel_multi_index(last_idx_nd, self.nd_shape)

            all_nd = np.array(
                np.unravel_index(np.arange(last_idx_1d+1), self.nd_shape)
            ).T

            files_list = [
                (
                    files_path.joinpath(*(f"{x:02d}" for x in t)) 
                ).with_suffix(".tar")
                for t in all_nd
            ]

            full_paths.extend(files_list)

        urls = [str(p) for p in full_paths]

        self.dataset = (
            wds.WebDataset(
                urls, 
                nodesplitter=wds.split_by_node, 
                workersplitter=wds.split_by_worker,
                shardshuffle=len(urls) if self.shuffle else False,
                ).map(self.decode_npz)
        )

        if self.mode == "train":
            self.dataset = self.dataset.map(self.augment_sample)

        return len(urls)

    def get_loader(self):
        num_shards = self.build_wds()
        if self.mode == "train":
            num_samples = num_shards * self.shard_size # not ideal, assumes all complete shards TODO either enforce this in processing or make processing add metadata with len of dataset in splits and use that /!\
            num_batches_per_epoch = num_samples // self.global_batch_size # wrong in general as well
            loader = (
                wds.WebLoader(
                    self.dataset,
                    batch_size=self.process_batch_size,
                    num_workers=self.num_workers,
                    persistent_workers=(self.num_workers > 0), 
                    pin_memory=torch.cuda.is_available(),
                    prefetch_factor=self.prefetch_factor,    
                )
                .with_length(num_batches_per_epoch, silent=True)
            )
        else:
            loader = (
                wds.WebLoader(
                    self.dataset,
                    batch_size=self.process_batch_size,
                    num_workers=self.num_workers,
                    persistent_workers=(self.num_workers > 0), 
                    pin_memory=torch.cuda.is_available(),
                    prefetch_factor=self.prefetch_factor,    
                )
            )
        return loader

# smoke test
if __name__ == "__main__":

    from data_processing.config import (
        TREE_DEPTH, 
        TREE_WIDTH, 
        SHARD_SIZE,
        processed_paths,
        hypersim_name,
        PROCESSED_HEIGHT,
        PROCESSED_WIDTH,
        MAX_COMPONENTS
    )

    train_splits_paths = [
        processed_paths["mixed"]["train"],
    ]

    eval_splits_paths = [
        processed_paths[hypersim_name]["test"],
    ]


    global_batch_size = 4
    world_size = 1
    num_workers = 0
    prefetch_factor = None
    tree_depth = TREE_DEPTH
    tree_width = TREE_WIDTH
    shard_size = SHARD_SIZE

    B = global_batch_size // world_size
    Hn = PROCESSED_HEIGHT
    Wn = PROCESSED_WIDTH
    P = 16
    K = MAX_COMPONENTS

    Hp = Hn//P
    Wp = Wn//P

    return_mode = "all"

    train_ds_builder = DatasetBuilder(
            return_mode,
            train_splits_paths,
            global_batch_size,
            world_size,
            num_workers,
            prefetch_factor,
            tree_depth,
            tree_width,
            shard_size,
            shuffle=True,
            mode="train",
    )

    eval_ds_builder = DatasetBuilder(
            return_mode,
            eval_splits_paths,
            global_batch_size,
            world_size,
            num_workers,
            prefetch_factor,
            tree_depth,
            tree_width,
            shard_size,
            shuffle=False,
            mode="eval",
    )

    train_loader = train_ds_builder.get_loader()
    eval_loader  =  eval_ds_builder.get_loader()

    train_batch = next(iter(train_loader))
    val_batch   = next(iter(eval_loader))

    (
        img,
        ray_dir,
        e_depth,
        topk_anchors,
        topk_anchor_e_depth,
        num_inst,
        pixel_inst,
        pixel_shift,
        horiz,
        verti
    ) = train_batch


    assert                 img.shape == (B,3,Hn,Wn)
    assert             ray_dir.shape == (B,3,Hn,Wn)
    assert             e_depth.shape == (B,Hn,Wn)
    assert        topk_anchors.shape == (B,Hp,Wp,K,2)
    assert topk_anchor_e_depth.shape == (B,K,Hp,Wp)
    assert            num_inst.shape == (B,Hp,Wp)
    assert          pixel_inst.shape == (B,Hn,Wn)
    assert         pixel_shift.shape == (B,Hn,Wn)
    assert               horiz.shape == (B,Hp,Wp-1,K,K)
    assert               verti.shape == (B,Hp-1,Wp,K,K)

    assert                 img.isfinite().all()
    assert             ray_dir.isfinite().all()
    assert             e_depth.isfinite().all()
    assert        topk_anchors.isfinite().all()
    assert topk_anchor_e_depth.isfinite().all()
    assert            num_inst.isfinite().all()
    assert          pixel_inst.isfinite().all()
    assert         pixel_shift.isfinite().all()
    assert               horiz.isfinite().all()
    assert               verti.isfinite().all()

    # ---------- photometric augmentation ----------

    img_test = torch.rand(3,Hn,Wn)

    img_aug = augment_photometric(img_test)

    assert img_aug.shape == img_test.shape
    assert img_aug.dtype == img_test.dtype
    assert img_aug.isfinite().all()
    assert (img_aug >= 0).all()
    assert (img_aug <= 1).all()

    import matplotlib.pyplot as plt
    plt.imshow(img[0].permute(1,2,0))