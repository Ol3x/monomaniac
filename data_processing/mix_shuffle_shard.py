# shuffle_shard.py
"""
Creates a mixed training dataset
with shuffled shards, stored as a new dataset named "mixed" in the processed datasets
path, with only one split, "train".
For each specific dataset split in processed, data is not mixed nor shuffled,
only sharded at the same location as the direct parent dir of files. This means that "train"
samples are sharded two times : once in mixed and once in their original processed split.
This allows training both on a mixed dataset as well as specific datasets.
"""
import tarfile
import random
import json
from pathlib import Path

import numpy as np

from data_processing.config import (
    PROCESSED_PATH, 
    TREE_DEPTH, 
    TREE_WIDTH, 
    SHARD_SIZE, 
    SPLITS_TO_MIX_PATHS,
)

from data_processing.ds_utils.ds_utils import load_txt, append_txt

def get_all_files_to_mix(
        splits_to_mix_paths : Path,
        tree_depth : int,
        tree_width : int,
):

    nd_shape = tuple([tree_width for _ in range(tree_depth + 1)])

    files_list = []

    for split_path in splits_to_mix_paths:

        files_path = split_path / "files"

        last_dir_path = files_path
        for _ in range(tree_depth):
            last_dir_path = sorted(
                [
                    p for p in last_dir_path.iterdir()
                    if p.is_dir()
                ]
            )[-1]
        last_file_path = sorted(
            [
                p for p in last_dir_path.iterdir()
                if p.suffix == ".npz"
            ]
        )[-1]

        dir_ids = [
            int(idx) for idx 
            in last_file_path.relative_to(files_path).parent.parts
        ]
        last_id = int(last_file_path.stem)
        last_idx_nd = tuple(dir_ids + [last_id])

        last_idx_1d = np.ravel_multi_index(last_idx_nd, nd_shape)

        all_nd = np.array(
            np.unravel_index(np.arange(last_idx_1d+1), nd_shape)
        ).T

        files = [
            files_path.joinpath(*(f"{x:02d}" for x in t)).with_suffix(".npz")
            for t in all_nd
        ]

        files_list.extend(files)

    return files_list

def get_shuffled_shards_lists(
        files_list : list[Path],
        shard_size : int,
) -> list[list[Path]]:
    rng = random.Random(42)
    files_list = rng.sample(files_list, len(files_list))

    sharding = [
        files_list[i:i+shard_size]
        for i in range(0, len(files_list), shard_size)
    ]

    return sharding


if __name__ == "__main__":

    psd_path = PROCESSED_PATH
    tree_depth = TREE_DEPTH
    tree_width = TREE_WIDTH
    shard_size = SHARD_SIZE
    splits_to_mix_paths = SPLITS_TO_MIX_PATHS
    
    mixed_ds_name = "mixed"

    nd_shape = tuple([tree_width for _ in range(tree_depth)]) # -1 because dir depth, not file this time

    for ds_path in psd_path.iterdir():
        if ds_path.name == mixed_ds_name:
            continue
        print(f"Processing {ds_path.name}...")
        for split in ["val", "test", "train"]:
            
            files_path = ds_path / split / "files"
            if not files_path.exists():
                continue
            print(f"--> {split} split")
            # get the list of last dirs
            last_dir_path = files_path
            for _ in range(tree_depth):
                last_dir_path = sorted(
                    [
                        p for p in last_dir_path.iterdir()
                        if p.is_dir()
                    ]
                )[-1]

            dir_ids = [
                int(idx) for idx 
                in last_dir_path.relative_to(files_path).parts
            ]

            last_idx_1d = np.ravel_multi_index(dir_ids, nd_shape)

            all_nd = np.array(
                np.unravel_index(np.arange(last_idx_1d+1), nd_shape)
            ).T

            for t in all_nd:
                dir_path = files_path.joinpath(*(f"{x:02d}" for x in t))
                tmp_shard_path   = dir_path.with_suffix(".tar.tmp")
                final_shard_path = dir_path.with_suffix(".tar")

                if tmp_shard_path.exists():
                    tmp_shard_path.unlink()

                with tarfile.open(tmp_shard_path, "w") as tar:
                    for i in range(tree_width):
                        npz_file = dir_path / f"{i:02d}.npz"
                        if npz_file.is_file():
                            tar.add(npz_file, arcname=npz_file.name)
                tmp_shard_path.replace(final_shard_path)

    # intentionally not indented inside the ds_path loop
    for split in ["train"]:

        mixed_path = psd_path / mixed_ds_name
        mixed_path.mkdir(exist_ok=True)

        files_list = get_all_files_to_mix(
            splits_to_mix_paths,
            tree_depth,
            tree_width,
        )

        sharding_path         = mixed_path / split /  "sharding.json"
        processed_shards_path = mixed_path / split /  "processed_shards.txt"
        error_shards_path     = mixed_path / split /  "error_shards.txt"
        shards_path           = mixed_path / split /  "files"

        shards_path.mkdir(exist_ok=True, parents=True)

        if not sharding_path.exists():
            sharding = get_shuffled_shards_lists(files_list, shard_size)
            with open(str(sharding_path), "w") as f:
                json.dump(
                    [[str(p) for p in shard] for shard in sharding],
                    f,
                    indent=2,
                )
        else:
            with open(str(sharding_path), "r") as f:
                sharding = [[Path(p) for p in shard] for shard in json.load(f)]

        processed_shards = load_txt(processed_shards_path)

        if not error_shards_path.exists():
            error_shards = set()
        else:
            with error_shards_path.open("r") as f:
                error_shards = {
                    int(line.strip().split("\t", 1)[0]) # used int here unlike ds_utils function
                    for line in f
                    if line.strip()
                }

        for shard_idx, shard in enumerate(sharding):
            if (
                (str(shard_idx) not in processed_shards) and
                (str(shard_idx) not in error_shards)
            ):            
                shard_idx_nd = np.unravel_index(shard_idx, nd_shape)
            
                tmp_shard_path = (
                    shards_path / Path(*(f"{num:02d}" for num in shard_idx_nd))
                ).with_suffix(".tar.tmp")
            
                final_shard_path = (
                    shards_path / Path(*(f"{num:02d}" for num in shard_idx_nd))
                ).with_suffix(".tar")

                if tmp_shard_path.exists():
                    tmp_shard_path.unlink()

                tmp_shard_path.parent.mkdir(parents=True, exist_ok=True)

                try :
                    with tarfile.open(tmp_shard_path, "w") as tar:
                        for file_idx, npz_file in enumerate(shard):
                            tar.add(npz_file, arcname=f"{file_idx:02d}.npz")
                    tmp_shard_path.replace(final_shard_path)
                    append_txt(
                        processed_shards_path, 
                        str(shard_idx),
                    )

                except Exception as e:
                    append_txt(
                        error_shards_path,
                        [f"{str(shard_idx)}\t{type(e).__name__}: {e}"])
                    if tmp_shard_path.exists():
                        tmp_shard_path.unlink()