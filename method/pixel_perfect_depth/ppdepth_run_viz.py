# ppdepth_run_viz.py

from pathlib import Path

import method.pixel_perfect_depth.ppdepth_config as cfg
from method.pixel_perfect_depth.ppdepth_pipeline import PPDepthPipeline

def run_viz_ppdepth(
    ds_path : str,
    max_samples : int,
    boundary_metrics : bool,
    laplacian : bool,
    out_dir = Path("out") / "viz",
):
    pipeline = PPDepthPipeline(
        ds_path             = ds_path,
        batch_size          = cfg.global_batch_size,
        num_workers         = cfg.num_workers,
        ppdepth_repo_dir    = cfg.ppdepth_repo_dir,
        ckpt_path           = cfg.ckpt_path,
        semantics_ckpt_path = cfg.semantics_ckpt_path,
        moge2_ckpt_path     = cfg.moge2_ckpt_path,
        tree_depth          = cfg.tree_depth,
        tree_width          = cfg.tree_width,
        use_ransac_with_moge_to_get_metric_depth = cfg.use_ransac_with_moge_to_get_metric_depth,
        boundary_metrics    = boundary_metrics,
    )

    pipeline.run_viz(max_samples, laplacian, out_dir)

# smoke test
if __name__ == "__main__":

    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    run_viz_ppdepth(
        ds_path=ds_path,
        max_samples=6,
        boundary_metrics = False,
        laplacian = False,
        out_dir = Path("debug"),
    )