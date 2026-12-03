# ours_enhancer_run_viz

from pathlib import Path

import method.ours_standalone.ours_standalone_config as main_cfg
import method.ours_enhancer.ours_enhancer_config as enhancer_cfg
from method.ours_enhancer.ours_enhancer_pipeline import (
    OursEnhancerBenchmarkPipeline
)

def run_viz_ours_enhancer(
    ds_path : str,
    regressor : str,
    max_samples : int,
    boundary_metrics : bool,
    laplacian : bool,
    out_dir = Path("out") / "viz",
):
    pipeline = OursEnhancerBenchmarkPipeline(
        ds_path            = ds_path,
        regressor          = regressor,
        depth_pro_repo_dir = enhancer_cfg.depth_pro_repo_dir,
        dav3_repo_dir      = enhancer_cfg.dav3_repo_dir,
        dav3_model_dir     = enhancer_cfg.dav3_model_dir,
        moge2_repo_dir     = enhancer_cfg.moge2_repo_dir,
        moge2_ckpt_path    = enhancer_cfg.moge2_ckpt_path,
        batch_size         = enhancer_cfg.batch_size,
        num_workers        = enhancer_cfg.num_workers,
        use_torch_compile  = enhancer_cfg.use_torch_compile,
        tree_depth         = main_cfg.tree_depth,
        tree_width         = main_cfg.tree_width,
        Hn                 = main_cfg.Hn,
        Wn                 = main_cfg.Wn,
        backbone           = main_cfg.backbone,
        dino_repo_dir      = main_cfg.dino_repo_dir,
        dino_ckpt_path     = main_cfg.dino_ckpt_path,
        ours_ckpt_path     = main_cfg.inference_ckpt_path,
        P                  = main_cfg.P,
        D                  = main_cfg.D,
        K                  = main_cfg.K,
        min_e_depth        = main_cfg.min_e_depth,
        max_e_depth        = main_cfg.max_e_depth,
        channels_last      = main_cfg.channels_last,
        boundary_metrics   = boundary_metrics,
    )

    pipeline.run_viz(max_samples, laplacian, out_dir)

# smoke test
if __name__ == "__main__":

    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    run_viz_ours_enhancer(
        ds_path=ds_path,
        regressor="moge2",
        max_samples=6,
        boundary_metrics=False,
        laplacian=False,
        out_dir=Path("debug"),
    )