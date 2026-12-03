# ours_standalone_benchmark.py

import method.ours_standalone.ours_standalone_config as cfg
from method.ours_standalone.ours_bmk_pipeline import OursStandaloneBenchmarkPipeline

def benchmark_ours_standalone(
    ds_path : str,
    boundary_metrics : bool,
):
    pipeline = OursStandaloneBenchmarkPipeline(
        ds_path           = ds_path,
        tree_depth        = cfg.tree_depth,
        tree_width        = cfg.tree_width,
        Hn                = cfg.Hn,
        Wn                = cfg.Wn,
        backbone          = cfg.backbone,
        dino_repo_dir     = cfg.dino_repo_dir,
        dino_ckpt_path    = cfg.dino_ckpt_path,
        dav3_repo_dir     = cfg.dav3_repo_dir,
        dav3_model_dir    = cfg.dav3_model_dir,
        ours_ckpt_path    = cfg.inference_ckpt_path,
        P                 = cfg.P,
        D                 = cfg.D,
        K                 = cfg.K,
        min_e_depth       = cfg.min_e_depth,
        max_e_depth       = cfg.max_e_depth,
        use_torch_compile = cfg.use_torch_compile,
        channels_last     = cfg.channels_last,
        batch_size        = cfg.global_batch_size,
        num_workers       = cfg.num_workers,
        boundary_metrics  = boundary_metrics,
    )

    metrics = pipeline.evaluate()
    return metrics

# smoke test
if __name__ == "__main__":

    from data_processing.config import format_paths, nyuv2_name
    ds_path = format_paths[nyuv2_name]["fmt"]

    metrics = benchmark_ours_standalone(ds_path, boundary_metrics = False)
    print(metrics)
    print("Smoke test passed")