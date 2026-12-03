# dav3_benchmark.py

import method.dav3.dav3_config as cfg

from method.dav3.dav3_pipeline import DAV3Pipeline


def benchmark_dav3(
        ds_path : str,
        boundary_metrics : bool,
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

    metrics = pipeline.evaluate()

    return metrics


# Smoke test
if __name__ == "__main__":

    from data_processing.config import (
        format_paths,
        nyuv2_name,
    )

    ds_path = format_paths[
        nyuv2_name
    ]["fmt"]

    metrics = benchmark_dav3(
        ds_path,
        boundary_metrics=False,
    )

    print(metrics)
    print("Smoke test passed")