# mda_benchmark.py

import method.mda.mda_config as cfg
from method.mda.mda_pipeline import MDAPipeline


def benchmark_mda(
    ds_path : str,
    boundary_metrics : bool,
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

    metrics = pipeline.evaluate()

    return metrics

# smoke test
if __name__ == "__main__":

    from data_processing.config import (
        format_paths,
        nyuv2_name,
    )

    ds_path = format_paths[nyuv2_name]["fmt"]

    metrics = benchmark_mda(
        ds_path,
        boundary_metrics=True,
    )

    print(metrics)
    print("Smoke test passed")