# moge2_benchmark.py

import method.moge2.moge2_config as cfg
from method.moge2.moge2_pipeline import MoGe2Pipeline


def benchmark_moge2(
    ds_path : str,
    boundary_metrics : bool,
):
    pipeline = MoGe2Pipeline(
        ds_path          = ds_path,
        batch_size       = cfg.global_batch_size,
        num_workers      = cfg.num_workers,
        moge2_repo_dir   = cfg.moge2_repo_dir,
        ckpt_path        = cfg.ckpt_path,
        resolution_level = cfg.resolution_level,
        num_tokens       = cfg.num_tokens,
        use_fp16         = cfg.use_fp16,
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

    metrics = benchmark_moge2(
        ds_path,
        boundary_metrics=True,
    )

    print(metrics)
    print("Smoke test passed")