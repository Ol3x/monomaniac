# benchmark_02.py
import json
from pathlib import Path
from functools import partial

from data_processing.config import (
    format_paths,
    nyuv2_name,
    diode_name,
    ibims_name,
)
from method.ours_standalone.ours_standalone_benchmark import benchmark_ours_standalone
from method.ours_enhancer.ours_enhancer_benchmark import benchmark_ours_enhancer
from method.depth_pro.depth_pro_benchmark import benchmark_depth_pro
from method.pixel_perfect_depth.ppdepth_benchmark import benchmark_ppdepth
from method.mda.mda_benchmark import benchmark_mda
from method.moge2.moge2_benchmark import benchmark_moge2
from method.dav2.dav2_benchmark import benchmark_dav2
from method.dav3.dav3_benchmark import benchmark_dav3

benchmark_name = "standard_metrics_real_datasets"

ds_paths = [
    format_paths[name]["fmt"]
    for name in [
        nyuv2_name,
        ibims_name,
        diode_name,
    ]
]

method_to_benchmark = {
    "ours_standalone"            : benchmark_ours_standalone,
    "ours_enhancer_depth_pro"    : partial(
        benchmark_ours_enhancer,
        regressor="depth_pro",
    ),
    "ours_enhancer_dav3"         : partial(
        benchmark_ours_enhancer,
        regressor="dav3",
    ),
    "ours_enhancer_moge2"        : partial(
        benchmark_ours_enhancer,
        regressor="moge2",
    ),
    # "depth-pro"                  : benchmark_depth_pro,
    # "pixel-perfect-depth"        : benchmark_ppdepth,
    # "mda"                        : benchmark_mda,
    # "moge2"                      : benchmark_moge2,
    # "dav2"                       : benchmark_dav2,
    # "dav3"                       : benchmark_dav3,
}

benchmark_path = Path("out/benchmarks") / benchmark_name
benchmark_path.mkdir(exist_ok=True, parents=True)

for method, bench_fn in method_to_benchmark.items():
    print(f"method : {method}")

    method_metrics = {}

    for ds_path in ds_paths:
        ds_name = ds_path.name

        print(f"--> dataset : {ds_name}")

        metrics = bench_fn(
            ds_path,
            boundary_metrics=False,
        )

        method_metrics[ds_name] = metrics

    out_path = benchmark_path / f"{benchmark_name}_{method}.json"

    with open(out_path, "w") as f:
        json.dump(
            method_metrics,
            f,
            indent=2,
        )