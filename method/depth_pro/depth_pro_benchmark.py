# depth_pro_benchmark.py

import method.depth_pro.depth_pro_config as cfg
from method.depth_pro.depth_pro_pipeline import DepthProPipeline

def benchmark_depth_pro(
    ds_path : str,
    boundary_metrics : bool,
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

    metrics = pipeline.evaluate()
    return metrics

# smoke test
if __name__ == "__main__":

    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    metrics = benchmark_depth_pro(ds_path, boundary_metrics=True)
    print(metrics)
    print("Smoke test passed")