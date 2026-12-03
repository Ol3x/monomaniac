# ppdepth_benchmark.py

import method.pixel_perfect_depth.ppdepth_config as cfg
from method.pixel_perfect_depth.ppdepth_pipeline import PPDepthPipeline

def benchmark_ppdepth(
    ds_path : str,
    boundary_metrics : bool,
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

    metrics = pipeline.evaluate()
    return metrics

# smoke test
if __name__ == "__main__":

    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    metrics = benchmark_ppdepth(ds_path, boundary_metrics=True)
    print(metrics)
    print("Smoke test passed")