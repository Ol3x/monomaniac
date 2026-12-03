# mda_run_viz.py

from pathlib import Path

import method.mda.mda_config as cfg
from method.mda.mda_pipeline import MDAPipeline


def run_viz_mda(
    ds_path : str,
    max_samples : int,
    boundary_metrics : bool,
    laplacian : bool,
    out_dir = Path("out") / "viz",
):
    pipeline = MDAPipeline(
        ds_path          = ds_path,
        batch_size       = cfg.global_batch_size,
        num_workers      = cfg.num_workers,
        mda_repo_dir     = cfg.mda_repo_dir,
        model_name       = cfg.model_name,
        use_sky_mask     = cfg.use_sky_mask,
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

    run_viz_mda(
        ds_path=ds_path,
        max_samples=6,
        boundary_metrics=False,
        laplacian=False,
        out_dir=Path("debug"),
    )