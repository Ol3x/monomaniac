# dav2_benchmark.py

import method.dav2.dav2_config as cfg
from method.dav2.dav2_pipeline import DAV2Pipeline


def benchmark_dav2(
    ds_path : str,
    boundary_metrics : bool,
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

    metrics = pipeline.evaluate()

    return metrics


# smoke test
if __name__ == "__main__":

    from data_processing.config import (
        format_paths,
        nyuv2_name,
    )

    ds_path = format_paths[nyuv2_name]["fmt"]

    metrics = benchmark_dav2(
        ds_path,
        boundary_metrics=True,
    )

    print(metrics)
    print("Smoke test passed")