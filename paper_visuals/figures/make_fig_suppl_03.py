# make_mesh_views_fig.py

from pathlib import Path
import subprocess

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from data_processing.config import wmg_indoor_name


METHODS = {
    "ours_standalone": "OursStandalone",
    "ours_enhancer_moge2": "OursEnhancer (MoGe2)",
    "mda": "MDA",
    "ppd": "PPD",
    "moge2": "MoGe2",
}

MACRO_COLUMNS = {
    "gt": "GT",
    **METHODS,
}

MESH_VIEW_INDICES = [
    0,
    1,
    2,
]

GRID_WSPACE = 0.02
GRID_HSPACE = 0.02

FULL_ROW_SCALE = 2.13


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------

SAMPLE_PATH = Path("out") / "viz" / wmg_indoor_name / "81"

OUT_PATH = Path("out") / "figures" / "mesh_views.pdf"


def get_mesh_viz_path(
    sample_path: Path,
    method: str,
    view_idx: int,
):
    return (
        sample_path /
        f"mesh_view_{view_idx:02d}_{method}.png"
    )


def load_viz(
    viz_path: Path,
):
    if not viz_path.is_file():
        raise FileNotFoundError(viz_path)

    return mpimg.imread(viz_path)


def show_viz(
    ax,
    viz,
):
    ax.imshow(
        viz,
        interpolation="none",
        aspect="equal",
    )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)


def get_row_height_ratios(
    sample_path: Path,
):
    row_height_ratios = []

    for view_idx in MESH_VIEW_INDICES:
        mesh_gt = load_viz(
            get_mesh_viz_path(
                sample_path=sample_path,
                method="gt",
                view_idx=view_idx,
            )
        )

        H, W = mesh_gt.shape[:2]

        row_height_ratios.append(
            FULL_ROW_SCALE * H / W
        )

    return row_height_ratios


def make_mesh_views_fig(
    sample_path,
    out_path=OUT_PATH,
):
    sample_path = Path(sample_path)

    n_cols = len(MACRO_COLUMNS)
    n_rows = len(MESH_VIEW_INDICES)

    row_height_ratios = get_row_height_ratios(
        sample_path=sample_path,
    )

    fig_width = 15.0
    macro_col_width = fig_width / n_cols

    fig_height = (
        macro_col_width
        * sum(row_height_ratios)
        / 2.0
    )

    fig = plt.figure(
        figsize=(fig_width, fig_height),
    )

    gs = fig.add_gridspec(
        nrows=n_rows,
        ncols=n_cols,
        width_ratios=[1.0] * n_cols,
        height_ratios=row_height_ratios,
        wspace=GRID_WSPACE,
        hspace=GRID_HSPACE,
    )

    bottom_axes = []

    for row_idx, view_idx in enumerate(
        MESH_VIEW_INDICES
    ):
        for col_idx, method in enumerate(MACRO_COLUMNS):
            viz_path = get_mesh_viz_path(
                sample_path=sample_path,
                method=method,
                view_idx=view_idx,
            )

            viz = load_viz(
                viz_path=viz_path,
            )

            ax = fig.add_subplot(
                gs[
                    row_idx,
                    col_idx,
                ]
            )

            show_viz(
                ax=ax,
                viz=viz,
            )

            if row_idx == n_rows - 1:
                bottom_axes.append(
                    (
                        ax,
                        MACRO_COLUMNS[method],
                    )
                )

    fig.subplots_adjust(
        left=0.005,
        right=0.995,
        top=0.995,
        bottom=0.085,
    )

    fig.canvas.draw()

    axes = fig.axes

    # -----------------------------------------------------------------------
    # Column separators
    # -----------------------------------------------------------------------

    for col_idx in range(1, n_cols):
        left_ax = axes[col_idx - 1]
        right_ax = axes[col_idx]

        x = (
            left_ax.get_position().x1
            + right_ax.get_position().x0
        ) / 2.0

        fig.add_artist(
            Line2D(
                [x, x],
                [0.085, 0.995],
                transform=fig.transFigure,
                color="black",
                linewidth=0.3,
            )
        )

    # -----------------------------------------------------------------------
    # Row separators
    # -----------------------------------------------------------------------

    for row_idx in range(1, n_rows):
        upper_ax = axes[(row_idx - 1) * n_cols]
        lower_ax = axes[row_idx * n_cols]

        y = (
            upper_ax.get_position().y0
            + lower_ax.get_position().y1
        ) / 2.0

        fig.add_artist(
            Line2D(
                [0.005, 0.995],
                [y, y],
                transform=fig.transFigure,
                color="black",
                linewidth=0.3,
            )
        )

    # -----------------------------------------------------------------------
    # Bottom method labels
    # -----------------------------------------------------------------------

    for ax, label in bottom_axes:
        pos = ax.get_position()

        center_x = (
            pos.x0 + pos.x1
        ) / 2.0

        fig.text(
            center_x,
            0.03,
            label,
            ha="center",
            va="center",
            fontsize=13,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        out_path,
        format=out_path.suffix.lstrip("."),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
    )

    compressed_path = out_path.with_name(
        f"{out_path.stem}_compressed.pdf"
    )

    subprocess.run(
        [
            "gs",
            "-sDEVICE=pdfwrite",
            "-dCompatibilityLevel=1.4",
            "-dPDFSETTINGS=/prepress",
            "-dNOPAUSE",
            "-dQUIET",
            "-dBATCH",
            f"-sOutputFile={compressed_path}",
            str(out_path),
        ],
        check=True,
    )

    compressed_path.replace(
        out_path
    )

    plt.close(fig)

    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    make_mesh_views_fig(
        sample_path=SAMPLE_PATH,
        out_path=OUT_PATH,
    )