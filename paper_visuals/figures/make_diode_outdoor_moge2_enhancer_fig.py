# make_diode_outdoor_moge2_enhancer_fig.py

from pathlib import Path
import subprocess

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


GRID_WSPACE = 0.02
GRID_HSPACE = 0.02

SAMPLE_PATH = (
    Path("out")
    / "viz"
    / "DIODE-Outdoor"
    / "15"
)

OUT_PATH = (
    Path("out")
    / "figures"
    / "diode_outdoor_moge2_enhancer.pdf"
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


def make_figure(
    sample_path: Path,
    out_path: Path,
):
    sample_path = Path(sample_path)
    out_path = Path(out_path)

    rgb = load_viz(
        sample_path / "rgb.png"
    )

    depth_moge2 = load_viz(
        sample_path / "z_depth_MoGe2.png"
    )

    depth_enhancer = load_viz(
        sample_path / "z_depth_ours_enhancer_moge2.png"
    )

    graph_02 = load_viz(
        sample_path / "graph_view_02.png"
    )

    graph_03 = load_viz(
        sample_path / "graph_view_03.png"
    )

    view_00_moge2 = load_viz(
        sample_path / "view_00_MoGe2.png"
    )

    view_01_moge2 = load_viz(
        sample_path / "view_01_MoGe2.png"
    )

    view_00_enhancer = load_viz(
        sample_path / "view_00_ours_enhancer_moge2.png"
    )

    view_01_enhancer = load_viz(
        sample_path / "view_01_ours_enhancer_moge2.png"
    )

    fig = plt.figure(
        figsize=(15.0, 9.0),
    )

    outer = fig.add_gridspec(
        nrows=2,
        ncols=3,
        width_ratios=[1.0, 1.0, 1.0],
        height_ratios=[1.0, 1.35],
        wspace=GRID_WSPACE,
        hspace=0.12,
    )

    # -----------------------------------------------------------------------
    # Top row
    # -----------------------------------------------------------------------

    ax_rgb = fig.add_subplot(
        outer[0, 0]
    )
    show_viz(
        ax_rgb,
        rgb,
    )

    ax_depth_moge2 = fig.add_subplot(
        outer[0, 1]
    )
    show_viz(
        ax_depth_moge2,
        depth_moge2,
    )

    ax_depth_enhancer = fig.add_subplot(
        outer[0, 2]
    )
    show_viz(
        ax_depth_enhancer,
        depth_enhancer,
    )

    # -----------------------------------------------------------------------
    # Bottom-left: graph views
    # -----------------------------------------------------------------------

    graph_gs = outer[1, 0].subgridspec(
        nrows=2,
        ncols=1,
        hspace=0.22,
    )

    ax_graph_02 = fig.add_subplot(
        graph_gs[0, 0]
    )
    show_viz(
        ax_graph_02,
        graph_02,
    )

    ax_graph_03 = fig.add_subplot(
        graph_gs[1, 0]
    )
    show_viz(
        ax_graph_03,
        graph_03,
    )

    # -----------------------------------------------------------------------
    # Bottom-middle: MoGe2 point-cloud views
    # -----------------------------------------------------------------------

    moge2_gs = outer[1, 1].subgridspec(
        nrows=2,
        ncols=1,
        hspace=0.22,
    )

    ax_moge2_00 = fig.add_subplot(
        moge2_gs[0, 0]
    )
    show_viz(
        ax_moge2_00,
        view_00_moge2,
    )

    ax_moge2_01 = fig.add_subplot(
        moge2_gs[1, 0]
    )
    show_viz(
        ax_moge2_01,
        view_01_moge2,
    )

    # -----------------------------------------------------------------------
    # Bottom-right: OursEnhancer (MoGe2) point-cloud views
    # -----------------------------------------------------------------------

    enhancer_gs = outer[1, 2].subgridspec(
        nrows=2,
        ncols=1,
        hspace=0.22,
    )

    ax_enhancer_00 = fig.add_subplot(
        enhancer_gs[0, 0]
    )
    show_viz(
        ax_enhancer_00,
        view_00_enhancer,
    )

    ax_enhancer_01 = fig.add_subplot(
        enhancer_gs[1, 0]
    )
    show_viz(
        ax_enhancer_01,
        view_01_enhancer,
    )

    fig.subplots_adjust(
        left=0.035,
        right=0.995,
        top=0.950,
        bottom=0.075,
    )

    fig.canvas.draw()

    # -----------------------------------------------------------------------
    # Labels below all images
    # -----------------------------------------------------------------------

    labeled_axes = [
        (
            ax_rgb,
            "Input",
        ),
        (
            ax_depth_moge2,
            "MoGe2 depth",
        ),
        (
            ax_depth_enhancer,
            "OursEnhancer (MoGe2) depth",
        ),
        (
            ax_graph_02,
            "OursEnhancer (MoGe2) graph, View 2",
        ),
        (
            ax_moge2_00,
            "MoGe2, View 0",
        ),
        (
            ax_enhancer_00,
            "OursEnhancer (MoGe2), View 0",
        ),
        (
            ax_graph_03,
            "OursEnhancer (MoGe2) graph, View 3",
        ),
        (
            ax_moge2_01,
            "MoGe2, View 1",
        ),
        (
            ax_enhancer_01,
            "OursEnhancer (MoGe2), View 1",
        ),
    ]

    for ax, label in labeled_axes:
        pos = ax.get_position()

        fig.text(
            (pos.x0 + pos.x1) / 2.0,
            pos.y0 - 0.006,
            label,
            ha="center",
            va="top",
            fontsize=16,
        )

    # -----------------------------------------------------------------------
    # Vertical separators
    # -----------------------------------------------------------------------

    top_row_axes = [
        ax_rgb,
        ax_depth_moge2,
        ax_depth_enhancer,
    ]

    for col_idx in range(1, 3):
        left_ax = top_row_axes[col_idx - 1]
        right_ax = top_row_axes[col_idx]

        x = (
            left_ax.get_position().x1
            + right_ax.get_position().x0
        ) / 2.0

        fig.add_artist(
            Line2D(
                [x, x],
                [0.035, 0.950],
                transform=fig.transFigure,
                color="black",
                linewidth=0.3,
            )
        )

    # -----------------------------------------------------------------------
    # Horizontal separator between macro rows
    # -----------------------------------------------------------------------

    y = (
        ax_rgb.get_position().y0
        - 0.035
    )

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
    # Horizontal separator inside lower row
    # -----------------------------------------------------------------------

    lower_sep_y = (
        ax_graph_02.get_position().y0
        - 0.035
    )

    fig.add_artist(
        Line2D(
            [0.035, 0.995],
            [lower_sep_y, lower_sep_y],
            transform=fig.transFigure,
            color="black",
            linewidth=0.3,
        )
    )

    # -----------------------------------------------------------------------
    # Save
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