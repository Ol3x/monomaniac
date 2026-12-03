# make_fig_02.py

from pathlib import Path

from data_processing.config import (
    format_paths,
    nyuv2_name,
    diode_name,
    ibims_name,
)
from paper_visuals.figures.make_comparison_fig import (
    make_comparison_fig,
    METHODS_PART_1,
    METHODS_PART_2,
)


ds_paths = [
    format_paths[name]["fmt"]
    for name in [
        nyuv2_name,
        ibims_name,
        diode_name,
    ]
]

ds_to_indices = {
        nyuv2_name  : [6,12,18,25,45,62,77,84,92,97],
        ibims_name  : [11,16,17,23,25,32,37,51,66,73],
        diode_name  : [20,23,29,53,60,65,70,72,89,95],
}

for ds_path in ds_paths:
    ds_name = ds_path.name
    make_comparison_fig(
        ds_path=ds_path,
        sample_indices=ds_to_indices[ds_name],
        laplacian=False,
        methods=METHODS_PART_1,
        part_name="part_1",
        file_prefix="depth_viz_",
        viz_dir=Path("out") / "viz",
        out_dir=Path("out") / "figures" / "fig_02",
    )

    make_comparison_fig(
        ds_path=ds_path,
        sample_indices=ds_to_indices[ds_name],
        laplacian=False,
        methods=METHODS_PART_2,
        part_name="part_2",
        file_prefix="depth_viz_",
        viz_dir=Path("out") / "viz",
        out_dir=Path("out") / "figures" / "fig_02",
    )