# dav3_run_viz.py

from pathlib import Path

import method.dav3.dav3_config as cfg

from method.dav3.dav3_pipeline import DAV3Pipeline


def run_viz_dav3(
    ds_path : str,
    max_samples : int,
    boundary_metrics : bool,
    laplacian : bool,
    out_dir = Path("out") / "viz",
):
    pipeline = DAV3Pipeline(
        ds_path          = ds_path,
        batch_size       = cfg.global_batch_size,
        num_workers      = cfg.num_workers,
        dav3_repo_dir    = cfg.dav3_repo_dir,
        model_dir        = cfg.model_dir,
        process_res      = cfg.process_res,
        tree_depth       = cfg.tree_depth,
        tree_width       = cfg.tree_width,
        boundary_metrics = boundary_metrics,
    )

    pipeline.run_viz(
        max_samples,
        laplacian,
        out_dir,
    )


# Smoke test
if __name__ == "__main__":

    from data_processing.config import (
        format_paths,
        nyuv2_name,
    )

    ds_path = format_paths[
        nyuv2_name
    ]["fmt"]

    run_viz_dav3(
        ds_path=ds_path,
        max_samples=6,
        boundary_metrics=False,
        laplacian=False,
        out_dir=Path("debug"),
    )