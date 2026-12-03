# depth_pro_run_viz.py

from pathlib import Path

import method.depth_pro.depth_pro_config as cfg
from method.depth_pro.depth_pro_pipeline import DepthProPipeline

def run_viz_depth_pro(
    ds_path : str,
    max_samples : int,
    boundary_metrics : bool,
    laplacian : bool,
    out_dir = Path("out") / "viz",
):
    pipeline = DepthProPipeline(
        ds_path            = ds_path,
        batch_size         = cfg.global_batch_size,
        num_workers        = cfg.num_workers,
        depth_pro_repo_dir = cfg.depth_pro_repo_dir,
        tree_depth         = cfg.tree_depth,
        tree_width         = cfg.tree_width,
        boundary_metrics   = boundary_metrics,
    )

    pipeline.run_viz(max_samples, laplacian, out_dir)

# smoke test
if __name__ == "__main__":

    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    run_viz_depth_pro(
        ds_path=ds_path,
        max_samples=6,
        boundary_metrics = False,
        laplacian = False,
        out_dir = Path("debug"),
    )
