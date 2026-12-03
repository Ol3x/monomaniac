# dav2_run_viz.py

from pathlib import Path

import method.dav2.dav2_config as cfg
from method.dav2.dav2_pipeline import DAV2Pipeline


def run_viz_dav2(
    ds_path : str,
    max_samples : int,
    boundary_metrics : bool,
    laplacian : bool,
    out_dir = Path("out") / "viz",
):
    pipeline = DAV2Pipeline(
        ds_path          = ds_path,
        batch_size       = cfg.global_batch_size,
        num_workers      = cfg.num_workers,
        repo_dir         = cfg.repo_dir,
        ckpt_path        = cfg.ckpt_path,
        encoder          = cfg.encoder,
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

    run_viz_dav2(
        ds_path=ds_path,
        max_samples=6,
        boundary_metrics=False,
        laplacian=False,
        out_dir=Path("debug"),
    )