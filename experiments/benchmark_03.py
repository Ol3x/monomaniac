# benchmark_03.py

import gc
import json
from pathlib import Path
from functools import partial

import torch
import numpy as np

from data_processing.config import (
    format_paths,
    wmg_indoor_name,
    ibims_name,
    nyuv2_name,
    diode_name,
)

from method.ours_standalone.ours_bmk_pipeline import (
    OursStandaloneBenchmarkPipeline,
)
import method.ours_standalone.ours_standalone_config as ours_cfg

from method.pixel_perfect_depth.ppdepth_metric_pcd_inference_pipeline import (
    PPDMetricPcdInferencePipeline,
)
import method.pixel_perfect_depth.ppdepth_config as ppd_cfg

from method.ours_enhancer.ours_enhancer_pipeline import (
    OursEnhancerBenchmarkPipeline,
)
import method.ours_enhancer.ours_enhancer_config as enhancer_cfg

from method.moge2.moge2_pipeline import (
    MoGe2Pipeline,
)
import method.moge2.moge2_config as moge2_cfg

from method.mda.mda_metric_pcd_inference_pipeline import (
    MDAMetricPcdInferencePipeline,
)
import method.mda.mda_config as mda_cfg

from method.depth_pro.depth_pro_pipeline import (
    DepthProPipeline,
)
import method.depth_pro.depth_pro_config as depth_pro_cfg

from method.dav2.dav2_pipeline import (
    DAV2Pipeline,
)
import method.dav2.dav2_config as dav2_cfg

from method.dav3.dav3_pipeline import (
    DAV3Pipeline,
)
import method.dav3.dav3_config as dav3_cfg


benchmark_name = "inference_cost"

datasets = [
    wmg_indoor_name,
    ibims_name,
    nyuv2_name,
    diode_name,
]

batch_size = 1
num_workers = 0

warmup = 10
num_samples = 100


def run_ours_standalone(ds_path):
    pipeline = OursStandaloneBenchmarkPipeline(
        ds_path           = ds_path,
        tree_depth        = ours_cfg.tree_depth,
        tree_width        = ours_cfg.tree_width,
        Hn                = ours_cfg.Hn,
        Wn                = ours_cfg.Wn,
        backbone          = ours_cfg.backbone,
        dino_repo_dir     = ours_cfg.dino_repo_dir,
        dino_ckpt_path    = ours_cfg.dino_ckpt_path,
        dav3_repo_dir     = ours_cfg.dav3_repo_dir,
        dav3_model_dir    = ours_cfg.dav3_model_dir,
        ours_ckpt_path    = ours_cfg.inference_ckpt_path,
        P                 = ours_cfg.P,
        D                 = ours_cfg.D,
        K                 = ours_cfg.K,
        min_e_depth       = ours_cfg.min_e_depth,
        max_e_depth       = ours_cfg.max_e_depth,
        use_torch_compile = ours_cfg.use_torch_compile,
        channels_last     = ours_cfg.channels_last,
        batch_size        = batch_size,
        num_workers       = num_workers,
        boundary_metrics  = False,
    )

    return pipeline

def run_ours_enhancer(ds_path, regressor):
    pipeline = OursEnhancerBenchmarkPipeline(
        ds_path            = ds_path,
        regressor          = regressor,
        depth_pro_repo_dir = enhancer_cfg.depth_pro_repo_dir,
        dav3_repo_dir      = enhancer_cfg.dav3_repo_dir,
        dav3_model_dir     = enhancer_cfg.dav3_model_dir,
        moge2_repo_dir     = enhancer_cfg.moge2_repo_dir,
        moge2_ckpt_path    = enhancer_cfg.moge2_ckpt_path,
        batch_size         = batch_size,
        num_workers        = num_workers,
        use_torch_compile  = ours_cfg.use_torch_compile,
        tree_depth         = ours_cfg.tree_depth,
        tree_width         = ours_cfg.tree_width,
        Hn                 = ours_cfg.Hn,
        Wn                 = ours_cfg.Wn,
        backbone           = ours_cfg.backbone,
        dino_repo_dir      = ours_cfg.dino_repo_dir,
        dino_ckpt_path     = ours_cfg.dino_ckpt_path,
        ours_ckpt_path     = ours_cfg.inference_ckpt_path,
        P                  = ours_cfg.P,
        D                  = ours_cfg.D,
        K                  = ours_cfg.K,
        min_e_depth        = ours_cfg.min_e_depth,
        max_e_depth        = ours_cfg.max_e_depth,
        channels_last      = ours_cfg.channels_last,
        boundary_metrics   = False,
    )

    return pipeline

def run_ppd(ds_path):
    pipeline = PPDMetricPcdInferencePipeline(
        ds_path                = ds_path,
        batch_size             = batch_size,
        num_workers            = num_workers,
        ppdepth_repo_dir       = ppd_cfg.ppdepth_repo_dir,
        ckpt_path              = ppd_cfg.ckpt_path,
        semantics_ckpt_path    = ppd_cfg.semantics_ckpt_path,
        moge2_ckpt_path        = ppd_cfg.moge2_ckpt_path,
        tree_depth             = ppd_cfg.tree_depth,
        tree_width             = ppd_cfg.tree_width,
        boundary_metrics       = False,
    )

    return pipeline

def run_moge2(ds_path):
    return MoGe2Pipeline(
        ds_path          = ds_path,
        batch_size       = batch_size,
        num_workers      = num_workers,
        moge2_repo_dir   = moge2_cfg.moge2_repo_dir,
        ckpt_path        = moge2_cfg.ckpt_path,
        resolution_level = moge2_cfg.resolution_level,
        num_tokens       = moge2_cfg.num_tokens,
        use_fp16         = moge2_cfg.use_fp16,
        tree_depth       = moge2_cfg.tree_depth,
        tree_width       = moge2_cfg.tree_width,
        boundary_metrics = False,
    )


def run_mda(ds_path):
    return MDAMetricPcdInferencePipeline(
        ds_path                = ds_path,
        batch_size             = batch_size,
        num_workers            = num_workers,
        mda_repo_dir           = mda_cfg.mda_repo_dir,
        model_name             = mda_cfg.model_name,
        use_sky_mask           = mda_cfg.use_sky_mask,
        moge2_repo_dir         = moge2_cfg.moge2_repo_dir,
        moge2_ckpt_path        = moge2_cfg.ckpt_path,
        moge2_resolution_level = moge2_cfg.resolution_level,
        moge2_num_tokens       = moge2_cfg.num_tokens,
        moge2_use_fp16         = moge2_cfg.use_fp16,
        tree_depth             = mda_cfg.tree_depth,
        tree_width             = mda_cfg.tree_width,
        boundary_metrics       = False,
    )


def run_depth_pro(ds_path):
    return DepthProPipeline(
        ds_path            = ds_path,
        batch_size         = batch_size,
        num_workers        = num_workers,
        depth_pro_repo_dir = depth_pro_cfg.depth_pro_repo_dir,
        tree_depth         = depth_pro_cfg.tree_depth,
        tree_width         = depth_pro_cfg.tree_width,
        boundary_metrics   = False,
    )


def run_dav2(ds_path):
    return DAV2Pipeline(
        ds_path          = ds_path,
        batch_size       = batch_size,
        num_workers      = num_workers,
        repo_dir         = dav2_cfg.repo_dir,
        ckpt_path        = dav2_cfg.ckpt_path,
        encoder          = dav2_cfg.encoder,
        tree_depth       = dav2_cfg.tree_depth,
        tree_width       = dav2_cfg.tree_width,
        boundary_metrics = False,
    )


def run_dav3(ds_path):
    return DAV3Pipeline(
        ds_path          = ds_path,
        batch_size       = batch_size,
        num_workers      = num_workers,
        dav3_repo_dir    = dav3_cfg.dav3_repo_dir,
        model_dir        = dav3_cfg.model_dir,
        process_res      = dav3_cfg.process_res,
        tree_depth       = dav3_cfg.tree_depth,
        tree_width       = dav3_cfg.tree_width,
        boundary_metrics = False,
    )

metric_alignment_methods = {
    "pixel-perfect-depth",
    "mda",
}

methods = {
    # "ours_standalone"         : run_ours_standalone,
    "ours_enhancer_depth_pro" : partial(
        run_ours_enhancer,
        regressor="depth_pro",
    ),
    # "ours_enhancer_dav3"      : partial(
    #     run_ours_enhancer,
    #     regressor="dav3",
    # ),
    "ours_enhancer_moge2"     : partial(
        run_ours_enhancer,
        regressor="moge2",
    ),
    # "pixel-perfect-depth"      : run_ppd,
    # "mda"                      : run_mda,
    "depth-pro"                : run_depth_pro,
    "moge2"                    : run_moge2,
    # "dav2"                     : run_dav2,
    # "dav3"                     : run_dav3,
}

benchmark_path = (
    Path("out")
    / "benchmarks"
    / benchmark_name
)

benchmark_path.mkdir(
    parents=True,
    exist_ok=True,
)

for method_name, build_pipeline in methods.items():
    print()
    print("=" * 80)
    print(method_name)
    print("=" * 80)

    method_results = {}

    method_times = {
        "relative_depth": [],
        "metric_alignment": [],
        "total": [],
    }

    for dataset_name in datasets:
        print()
        print(f"Dataset : {dataset_name}")

        ds_path = format_paths[dataset_name]["fmt"]

        torch.cuda.empty_cache()
        gc.collect()

        pipeline = build_pipeline(
            ds_path
        )

        result, times = pipeline.evaluate_inference_cost(
            warmup=warmup,
            num_samples=num_samples,
            return_times=True,
            metric_alignment=(
                method_name
                in metric_alignment_methods
            ),
        )

        method_results[dataset_name] = result

        for key in method_times:
            method_times[key].append(
                times[key]
            )

        del pipeline

        gc.collect()
        torch.cuda.empty_cache()

    for key in method_times:
        method_times[key] = np.concatenate(
            method_times[key]
        )

    relative_depth_times = (
        method_times["relative_depth"]
    )

    metric_alignment_times = (
        method_times["metric_alignment"]
    )

    total_times = (
        method_times["total"]
    )

    method_results["aggregated"] = {
        "relative_depth_mean_ms": (
            relative_depth_times.mean() * 1000
        ),
        "relative_depth_median_ms": (
            np.median(relative_depth_times) * 1000
        ),
        "relative_depth_std_ms": (
            relative_depth_times.std() * 1000
        ),
        "metric_alignment_mean_ms": (
            metric_alignment_times.mean() * 1000
        ),
        "metric_alignment_median_ms": (
            np.median(metric_alignment_times) * 1000
        ),
        "metric_alignment_std_ms": (
            metric_alignment_times.std() * 1000
        ),
        "mean_ms": (
            total_times.mean() * 1000
        ),
        "median_ms": (
            np.median(total_times) * 1000
        ),
        "std_ms": (
            total_times.std() * 1000
        ),
        "fps": (
            1.0 / np.median(total_times)
        ),
        "peak_vram_gb": max(
            method_results[dataset_name]["peak_vram_gb"]
            for dataset_name in datasets
        ),
    }

    out_path = (
        benchmark_path
        / f"{benchmark_name}_{method_name}.json"
    )

    with open(out_path, "w") as f:
        json.dump(
            method_results,
            f,
            indent=2,
        )

    print(f"Saved to {out_path}")