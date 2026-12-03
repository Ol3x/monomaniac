# get_viz_data.py

from pathlib import Path
from functools import partial

from data_processing.config import (
    format_paths,
    wmg_indoor_name,
    nyuv2_name,
    diode_name,
    diode_outdoor_name,
    ibims_name,
)
from method.ours_standalone.ours_standalone_run_viz import run_viz_ours_standalone
from method.ours_enhancer.ours_enhancer_run_viz import run_viz_ours_enhancer
from method.depth_pro.depth_pro_run_viz import run_viz_depth_pro
from method.pixel_perfect_depth.ppdepth_run_viz import run_viz_ppdepth
from method.mda.mda_run_viz import run_viz_mda
from method.moge2.moge2_run_viz import run_viz_moge2
from method.dav2.dav2_run_viz import run_viz_dav2
from method.dav3.dav3_run_viz import run_viz_dav3

ds_paths_good_boundaries = [
    # format_paths[wmg_indoor_name]["fmt"],
]

ds_paths_bad_boundaries = [
    format_paths[name]["fmt"]
    for name in [
        # nyuv2_name,
        # ibims_name,
        # diode_name,
        diode_outdoor_name,
    ]
]

method_to_viz_fns = {
    # "ours"                       : run_viz_ours_standalone,
    # "ours_enhancer_depth_pro"    : partial(
    #     run_viz_ours_enhancer,
    #     regressor="depth_pro",
    # ),
    # "ours_enhancer_dav3"         : partial(
    #     run_viz_ours_enhancer,
    #     regressor="dav3",
    # ),
    # "ours_enhancer_moge2"        : partial(
    #     run_viz_ours_enhancer,
    #     regressor="moge2",
    # ),
    # "depth-pro"                  : run_viz_depth_pro,
    # "pixel-perfect-depth"        : run_viz_ppdepth,
    "mda"                        : run_viz_mda,
    # "moge2"                      : run_viz_moge2,
    # "dav2"                       : run_viz_dav2,
    # "dav3"                       : run_viz_dav3,
}

for method, viz_fn in method_to_viz_fns.items():
    print(f"Method : {method}")

    for ds_path in ds_paths_good_boundaries:
        ds_name = ds_path.name
        print(f"--> Dataset : {ds_name}")

        viz_fn(
            ds_path=ds_path,
            max_samples=100,
            boundary_metrics = True,
            laplacian = True,
            out_dir = Path("out") / "viz",
        )

    for ds_path in ds_paths_bad_boundaries:
        ds_name = ds_path.name
        print(f"--> Dataset : {ds_name}")

        viz_fn(
            ds_path=ds_path,
            max_samples=100,
            boundary_metrics = False,
            laplacian = False,
            out_dir = Path("out") / "viz",
        )