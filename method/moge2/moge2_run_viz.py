# moge2_run_viz.py

from pathlib import Path

import method.moge2.moge2_config as cfg
from method.moge2.moge2_pipeline import MoGe2Pipeline


def run_viz_moge2(
    ds_path : str,
    max_samples : int,
    boundary_metrics : bool,
    laplacian : bool,
    out_dir = Path("out") / "viz",
):
    pipeline = MoGe2Pipeline(
        ds_path          = ds_path,
        batch_size       = cfg.global_batch_size,
        num_workers      = cfg.num_workers,
        moge2_repo_dir   = cfg.moge2_repo_dir,
        ckpt_path        = cfg.ckpt_path,
        resolution_level = cfg.resolution_level,
        num_tokens       = cfg.num_tokens,
        use_fp16         = cfg.use_fp16,
        tree_depth       = cfg.tree_depth,
        tree_width       = cfg.tree_width,
        boundary_metrics = boundary_metrics,
    )

    pipeline.run_viz(
        max_samples,
        laplacian,
        out_dir,
    )


# smoke test
if __name__ == "__main__":

    from data_processing.config import (
        format_paths,
        nyuv2_name,
    )

    ds_path = format_paths[nyuv2_name]["fmt"]

    run_viz_moge2(
        ds_path=ds_path,
        max_samples=6,
        boundary_metrics=False,
        laplacian=False,
        out_dir=Path("debug"),
    )