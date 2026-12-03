# make_fig_01.py

from pathlib import Path

from data_processing.config import format_paths, wmg_indoor_name
from paper_visuals.figures.make_comparison_fig import (
    make_comparison_fig,
    METHODS_PART_1,
    METHODS_PART_2,
)


ds_paths = [
    format_paths[wmg_indoor_name]["fmt"],
]

sample_indices = [0, 1, 2, 3, 4, 5, 6]

for ds_path in ds_paths:
    make_comparison_fig(
        ds_path=ds_path,
        sample_indices=sample_indices,
        laplacian=True,
        methods=METHODS_PART_1,
        part_name="part_1",
        file_prefix="depth_with_lplc_viz_",
        viz_dir=Path("out") / "viz",
        out_dir=Path("out") / "figures" / "fig_01",
    )

    make_comparison_fig(
        ds_path=ds_path,
        sample_indices=sample_indices,
        laplacian=True,
        methods=METHODS_PART_2,
        part_name="part_2",
        file_prefix="depth_with_lplc_viz_",
        viz_dir=Path("out") / "viz",
        out_dir=Path("out") / "figures" / "fig_01",
    )