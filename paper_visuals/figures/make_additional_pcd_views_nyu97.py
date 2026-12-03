# make_nyu97_pcd_comparison_fig.py

from pathlib import Path
import subprocess

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METHODS = {
    "ours_enhancer_moge2": "OursEnhancer (MoGe2)",
    "ours_standalone": "OursStandalone",
    "MDA": "MDA",
    "PPD": "PPD",
}

GRID_WSPACE = 0.02
GRID_HSPACE = 0.02

FULL_ROW_SCALE = 2.13

# Displayed view index -> source filename view index.
#
# The figure remains ordered as View 0, 1, 2, 3, 4,
# but source views 2 and 3 are swapped.
VIEW_MAPPING = [
    (0, 0),
    (1, 1),
    (2, 3),
    (3, 2),
    (4, 4),
]


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------

SAMPLE_PATH = (
    Path("/mnt/hdd/pain_viz/viz")
    / "NYU-Depth-V2"
    / "97"
)

OUT_PATH = (
    Path("out")
    / "figures"
    / "nyu97_pcd_comparison.pdf"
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


def get_pcd_viz_path(
    sample_path: Path,
    method: str,
    source_view_idx: int,
):
    path = (
        sample_path
        / f"view_{source_view_idx:02d}_{method}.png"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def get_row_height_ratios(
    sample_path: Path,
):
    # -----------------------------------------------------------------------
    # Top row.
    #
    # Each top image spans two of the four method columns, so its effective
    # display width is twice the width of a point-cloud cell.
    # -----------------------------------------------------------------------

    rgb = load_viz(
        sample_path / "rgb.png"
    )

    rgb_H, rgb_W = rgb.shape[:2]

    top_row_ratio = (
        2.0
        * FULL_ROW_SCALE
        * rgb_H
        / rgb_W
    )

    # -----------------------------------------------------------------------
    # Point-cloud rows.
    # -----------------------------------------------------------------------

    first_method = next(iter(METHODS.keys()))

    pcd_row_ratios = []

    for _, source_view_idx in VIEW_MAPPING:
        pcd = load_viz(
            get_pcd_viz_path(
                sample_path=sample_path,
                method=first_method,
                source_view_idx=source_view_idx,
            )
        )

        pcd_H, pcd_W = pcd.shape[:2]

        pcd_row_ratios.append(
            FULL_ROW_SCALE
            * pcd_H
            / pcd_W
        )

    return [
        top_row_ratio,
        *pcd_row_ratios,
    ]


def make_figure(
    sample_path: Path,
    out_path: Path,
):
    sample_path = Path(sample_path)
    out_path = Path(out_path)

    n_cols = len(METHODS)
    n_rows = 1 + len(VIEW_MAPPING)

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

    axes_grid = [
        [None] * n_cols
        for _ in range(n_rows)
    ]

    # -----------------------------------------------------------------------
    # Top row:
    #   columns 0-1 -> input RGB
    #   columns 2-3 -> ground-truth depth
    # -----------------------------------------------------------------------

    rgb = load_viz(
        sample_path / "rgb.png"
    )

    gt_depth = load_viz(
        sample_path / "z_depth_true.png"
    )

    ax_rgb = fig.add_subplot(
        gs[0, 0:2]
    )

    show_viz(
        ax=ax_rgb,
        viz=rgb,
    )

    axes_grid[0][0] = ax_rgb
    axes_grid[0][1] = ax_rgb

    ax_gt = fig.add_subplot(
        gs[0, 2:4]
    )

    show_viz(
        ax=ax_gt,
        viz=gt_depth,
    )

    axes_grid[0][2] = ax_gt
    axes_grid[0][3] = ax_gt

    # -----------------------------------------------------------------------
    # Point-cloud rows.
    #
    # displayed_view_idx is what the reader sees.
    # source_view_idx is the actual filename loaded.
    # -----------------------------------------------------------------------

    bottom_axes = []

    for row_idx, (
        displayed_view_idx,
        source_view_idx,
    ) in enumerate(
        VIEW_MAPPING,
        start=1,
    ):
        for col_idx, (
            method,
            method_label,
        ) in enumerate(METHODS.items()):

            viz_path = get_pcd_viz_path(
                sample_path=sample_path,
                method=method,
                source_view_idx=source_view_idx,
            )

            viz = load_viz(
                viz_path
            )

            ax = fig.add_subplot(
                gs[row_idx, col_idx]
            )

            axes_grid[row_idx][col_idx] = ax

            show_viz(
                ax=ax,
                viz=viz,
            )

            if col_idx == 0:
                ax.text(
                    -0.025,
                    0.5,
                    f"View {displayed_view_idx}",
                    transform=ax.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=20,
                )

            if row_idx == n_rows - 1:
                bottom_axes.append(
                    (
                        ax,
                        method_label,
                    )
                )

    fig.subplots_adjust(
        left=0.035,
        right=0.995,
        top=0.995,
        bottom=0.060,
    )

    fig.canvas.draw()

    # -----------------------------------------------------------------------
    # Vertical separators between method columns.
    #
    # Start below the top row because that row contains two images spanning
    # two columns each.
    # -----------------------------------------------------------------------

    first_pcd_row = axes_grid[1]

    pcd_top = max(
        ax.get_position().y1
        for ax in first_pcd_row
    )

    for col_idx in range(1, n_cols):
        left_ax = axes_grid[1][col_idx - 1]
        right_ax = axes_grid[1][col_idx]

        x = (
            left_ax.get_position().x1
            + right_ax.get_position().x0
        ) / 2.0

        fig.add_artist(
            Line2D(
                [x, x],
                [0.060, pcd_top],
                transform=fig.transFigure,
                color="black",
                linewidth=0.3,
            )
        )

    # -----------------------------------------------------------------------
    # Separator between RGB and GT depth in the top row.
    # -----------------------------------------------------------------------

    x_top = (
        ax_rgb.get_position().x1
        + ax_gt.get_position().x0
    ) / 2.0

    fig.add_artist(
        Line2D(
            [x_top, x_top],
            [
                min(
                    ax_rgb.get_position().y0,
                    ax_gt.get_position().y0,
                ),
                max(
                    ax_rgb.get_position().y1,
                    ax_gt.get_position().y1,
                ),
            ],
            transform=fig.transFigure,
            color="black",
            linewidth=0.3,
        )
    )

    # -----------------------------------------------------------------------
    # Horizontal separators.
    # -----------------------------------------------------------------------

    for row_idx in range(1, n_rows):
        if row_idx == 1:
            upper_ax = ax_rgb
        else:
            upper_ax = axes_grid[row_idx - 1][0]

        lower_ax = axes_grid[row_idx][0]

        y = (
            upper_ax.get_position().y0
            + lower_ax.get_position().y1
        ) / 2.0

        fig.add_artist(
            Line2D(
                [0.035, 0.995],
                [y, y],
                transform=fig.transFigure,
                color="black",
                linewidth=0.3,
            )
        )

    # -----------------------------------------------------------------------
    # Top labels.
    # -----------------------------------------------------------------------

    rgb_pos = ax_rgb.get_position()
    gt_pos = ax_gt.get_position()

    fig.text(
        (rgb_pos.x0 + rgb_pos.x1) / 2.0,
        rgb_pos.y1 + 0.003,
        "Input",
        ha="center",
        va="bottom",
        fontsize=20,
    )

    fig.text(
        (gt_pos.x0 + gt_pos.x1) / 2.0,
        gt_pos.y1 + 0.003,
        "GT depth (Kinect, with artifacts and missing data)",
        ha="center",
        va="bottom",
        fontsize=20,
    )

    # -----------------------------------------------------------------------
    # Method labels below the final point-cloud row.
    # -----------------------------------------------------------------------

    for ax, label in bottom_axes:
        pos = ax.get_position()

        center_x = (
            pos.x0
            + pos.x1
        ) / 2.0

        fig.text(
            center_x,
            0.023,
            label,
            ha="center",
            va="center",
            fontsize=20,
        )

    # -----------------------------------------------------------------------
    # Save at high resolution.
    # -----------------------------------------------------------------------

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

    # -----------------------------------------------------------------------
    # Loss-minimizing PDF compression.
    # -----------------------------------------------------------------------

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

    print(
        f"Saved figure: {out_path}"
    )


if __name__ == "__main__":
    make_figure(
        sample_path=SAMPLE_PATH,
        out_path=OUT_PATH,
    )