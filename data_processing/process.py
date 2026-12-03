# process.py
from pathlib import Path

import cv2
import numpy as np

from data_processing.config import (
    TREE_DEPTH, 
    TREE_WIDTH, 
    standardize_paths, 
    PROCESSED_PATH, 
    MAX_COMPONENTS,
    PROCESSED_HEIGHT,
    PROCESSED_WIDTH,
    MIN_E_DEPTH,
)
from data_processing.ds_utils.ds_utils import load_txt, load_error_txt, append_txt, append_error_files
from data_processing.patch_process import get_patch_inst_labels

def get_std_files_list(
        std_split_path : Path,
        tree_depth     : int,
        tree_width     : int,
):
    nd_shape = tuple([tree_width for _ in range(tree_depth + 1)])

    files_path = std_split_path / "files"

    last_file_path = files_path
    for _ in range(tree_depth + 1):
        last_file_path = sorted(p for p in last_file_path.iterdir())[-1]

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

    return [
        files_path.joinpath(*(f"{x:02d}" for x in t)).with_suffix(".npz")
        for t in all_nd
    ]

def process_file(
    std_file: Path,
    new_file_path: Path,
    mirror_augmentation : bool,
    std_ds_path: Path,
    new_idx_1d : int,
    new_idx_nd : tuple,
    processed_files_path : Path,
    error_files_path : Path,
    processed_width : int,
    processed_height : int,
    max_components: int,
    min_e_depth: float,
    processed_files: set,
    error_files: set,
    nd_shape: tuple,
    files_path: Path,
) -> tuple[Path, int, tuple]:
    """
    Process a single file with optional augmentation.
    Returns (next_file_path, new_idx_1d, new_idx_nd)
    """
    provenance_std_base = std_file.relative_to(std_ds_path).as_posix()
    provenance_std = provenance_std_base.replace(
        ".npz", 
        "_mirror.npz",
    ) if mirror_augmentation else provenance_std_base

    if provenance_std in processed_files or provenance_std in error_files:
        return new_file_path, new_idx_1d, new_idx_nd
    try:
        with np.load(std_file) as sample:
            img = sample["img"]
            ray_dir = sample["ray"] # TODO put sample["ray_dir"] for v1 and sample["ray"] for v2 
            e_depth = sample["e_depth"] #sample["dist"] # using old names. Use "e_depth" instead of "dist" for a dataset standardized with new names 
            provenance_raw = sample["provenance"].item()

        # Apply horizontal mirror
        if mirror_augmentation:
            img = img[:, ::-1, ...]
            ray_dir = ray_dir[:, ::-1, ...]
            ray_dir[..., 0] *= -1
            e_depth = e_depth[:, ::-1, ...]


        # Resize
        img = cv2.resize(
            img, 
            (processed_width, processed_height),
            interpolation=cv2.INTER_NEAREST,
        )

        e_depth = cv2.resize(
            e_depth, 
            (processed_width, processed_height),
            interpolation=cv2.INTER_NEAREST,
        )

        ray_dir = cv2.resize(
            ray_dir, 
            (processed_width, processed_height),
            interpolation=cv2.INTER_LINEAR,
        )
        ray_dir /= np.linalg.norm(ray_dir, axis=-1, keepdims=True)

        e_depth = np.maximum(e_depth, min_e_depth)

        (
            topk_anchors, 
            topk_anchor_e_depth, 
            num_inst, 
            pixel_inst, 
            pixel_shift,
            horiz,
            verti,
        ) = get_patch_inst_labels(ray_dir, e_depth, max_components)


        # Save
        new_file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_file_path = new_file_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_file_path,
            img=img,
            ray_dir=ray_dir,
            e_depth=e_depth,
            topk_anchors=topk_anchors,
            topk_anchor_e_depth=topk_anchor_e_depth,
            num_inst=num_inst,
            pixel_inst=pixel_inst,
            pixel_shift=pixel_shift,
            provenance_raw=provenance_raw,
            provenance_std=provenance_std,
            horiz=horiz,
            verti=verti,
        )
        tmp_file_path.replace(new_file_path)
        if tmp_file_path.exists():
            tmp_file_path.unlink()
        processed_files.add(provenance_std)
        append_txt(processed_files_path, [provenance_std])


        # Update index
        new_idx_1d += 1
        new_idx_nd = np.unravel_index(new_idx_1d, nd_shape)

        new_file_path = (
            files_path / Path(*[f"{num:02d}" for num in new_idx_nd])
        ).with_suffix(".npz")

        return new_file_path, new_idx_1d, new_idx_nd

    except Exception as e:
        if "tmp_file_path" in locals() and tmp_file_path.exists():
            tmp_file_path.unlink()

        append_error_files(error_files_path, provenance_std, e)
        error_files.add(provenance_std)
        print(f"[ERROR] {provenance_std}: {type(e).__name__}: {e}")
        return new_file_path, new_idx_1d, new_idx_nd
    

if __name__ == "__main__":

    processed_path   = PROCESSED_PATH
    tree_depth       = TREE_DEPTH
    tree_width       = TREE_WIDTH
    max_components   = MAX_COMPONENTS
    processed_height = PROCESSED_HEIGHT
    processed_width  = PROCESSED_WIDTH
    min_e_depth      = MIN_E_DEPTH

    for ds_name in standardize_paths.keys():
        print(f"Processing {ds_name}...")
        std_ds_path = standardize_paths[ds_name]["std"]
        psd_ds_path = processed_path / ds_name

        for split in ["train", "val", "test"]:
            print(f"-->{split} split...")
            
            std_split_path = std_ds_path / split
            if not std_split_path.exists():
                continue
            psd_split_path = psd_ds_path / split

            std_files_list = get_std_files_list(
                std_split_path,
                tree_depth,
                tree_width,
            )

            processed_files_path  = psd_split_path /  "processed_files.txt"
            error_files_path      = psd_split_path /  "error_files.txt"

            files_path            = psd_split_path /  "files"
            files_path.mkdir(exist_ok=True, parents=True)

            processed_files = load_txt(processed_files_path)
            error_files     = load_error_txt(error_files_path)

            nd_shape = tuple([TREE_WIDTH for _ in range(TREE_DEPTH + 1)])
            has_children = any(files_path.iterdir())
            if not has_children :
                new_idx_1d = 0
                new_idx_nd = np.unravel_index(new_idx_1d, nd_shape)
                new_file_path = (
                    files_path / Path(*(f"{num:02d}" for num in new_idx_nd))
                ).with_suffix(".npz")
            else:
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
                        if p.suffix == ".npz" and ".tmp" not in p.name
                    ]
                )[-1]

                dir_ids = [int(idx) for idx in last_file_path.relative_to(files_path).parent.parts]
                file_id = int(last_file_path.stem)
                idx_nd = tuple(dir_ids + [file_id])
                
                idx_1d = np.ravel_multi_index(idx_nd, nd_shape)
                new_idx_1d = idx_1d + 1
                new_idx_nd = np.unravel_index(new_idx_1d, nd_shape)

                new_file_path = (
                    files_path / Path(*(f"{num:02d}" for num in new_idx_nd))
                ).with_suffix(".npz")

            for std_file in std_files_list:
                
                # Process original
                new_file_path, new_idx_1d, new_idx_nd = process_file(
                    std_file, 
                    new_file_path, 
                    mirror_augmentation=False,
                    std_ds_path=std_ds_path,
                    new_idx_1d=new_idx_1d,
                    new_idx_nd=new_idx_nd,
                    processed_files_path=processed_files_path,
                    error_files_path=error_files_path, 
                    processed_width=processed_width,
                    processed_height=processed_height, 
                    max_components=max_components,
                    min_e_depth=min_e_depth, 
                    processed_files=processed_files,
                    error_files=error_files, 
                    nd_shape=nd_shape, 
                    files_path=files_path,
                )

                # Process mirror
                new_file_path, new_idx_1d, new_idx_nd = process_file(
                    std_file, 
                    new_file_path, 
                    mirror_augmentation=True,
                    std_ds_path=std_ds_path, 
                    new_idx_1d=new_idx_1d,
                    new_idx_nd=new_idx_nd,
                    processed_files_path=processed_files_path,
                    error_files_path=error_files_path, 
                    processed_width=processed_width,
                    processed_height=processed_height, 
                    max_components=max_components,
                    min_e_depth=min_e_depth, 
                    processed_files=processed_files,
                    error_files=error_files, 
                    nd_shape=nd_shape, 
                    files_path=files_path,
                )