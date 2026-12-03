# make_raw_vs_aligned_pcd_fig.py

from pathlib import Path
import subprocess

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METHODS = {
    "MDA": "MDA",
    "PPD": "PPD",
    "OursStandalone": "OursStandalone",
}

VIEW_INDICES = [
    0,
    1,
]

ALIGNMENTS = {
    "raw": "Raw",
    "aligned": "Aligned",
}

GRID_WSPACE = 0.02
GRID_HSPACE = 0.02


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------

SAMPLE_PATH = (
    Path("out")
    / "viz"
    / "NYU-Depth-V2"
    / "18"
)

OUT_PATH = (
    Path("out")
    / "figures"
    / "raw_vs_aligned_point_clouds.pdf"
)


def get_viz_path(
    sample_path: Path,
    alignment: str,
    view_idx: int,
    method: str,
):
    return (
        sample_path
        / f"{alignment}_{view_idx:02d}_{method}.png"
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


def make_raw_vs_aligned_pcd_fig(
    sample_path,
    out_path=OUT_PATH,
):
    sample_path = Path(sample_path)

    n_cols = len(METHODS)
    n_rows = len(VIEW_INDICES) * len(ALIGNMENTS)

    first_method = next(iter(METHODS))

    first_viz = load_viz(
        get_viz_path(
            sample_path=sample_path,
            alignment="raw",
            view_idx=VIEW_INDICES[0],
            method=first_method,
        )
    )

    H, W = first_viz.shape[:2]
    image_aspect = H / W

    fig_width = 12.0
    col_width = fig_width / n_cols

    fig_height = (
        col_width
        * image_aspect
        * n_rows
    )

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(fig_width, fig_height),
        squeeze=False,
    )

    # -----------------------------------------------------------------------
    # Method titles
    # -----------------------------------------------------------------------

    for col_idx, (_, label) in enumerate(METHODS.items()):
        axes[0, col_idx].set_title(
            label,
            fontsize=13,
            pad=10,
        )

    # -----------------------------------------------------------------------
    # Images
    # -----------------------------------------------------------------------

    row_idx = 0

    for view_idx in VIEW_INDICES:
        for alignment, alignment_label in ALIGNMENTS.items():
            for col_idx, method in enumerate(METHODS):
                viz_path = get_viz_path(
                    sample_path=sample_path,
                    alignment=alignment,
                    view_idx=view_idx,
                    method=method,
                )

                viz = load_viz(
                    viz_path=viz_path,
                )

                show_viz(
                    ax=axes[row_idx, col_idx],
                    viz=viz,
                )

            row_idx += 1

    # -----------------------------------------------------------------------
    # Layout
    # -----------------------------------------------------------------------

    fig.subplots_adjust(
        left=0.08,
        right=0.995,
        top=0.97,
        bottom=0.01,
        wspace=GRID_WSPACE,
        hspace=GRID_HSPACE,
    )

    fig.canvas.draw()

    for row_idx in range(n_rows):
        pos = axes[row_idx, 0].get_position()

        center_y = (
            pos.y0 + pos.y1
        ) / 2.0

        view_idx = VIEW_INDICES[
            row_idx // len(ALIGNMENTS)
        ]

        alignment = list(ALIGNMENTS.values())[
            row_idx % len(ALIGNMENTS)
        ]

        fig.text(
            0.035,
            center_y,
            f"View {view_idx:02d}\n{alignment}",
            ha="center",
            va="center",
            rotation=90,
            fontsize=12,
        )

    # -----------------------------------------------------------------------
    # Thin vertical separators between methods
    # -----------------------------------------------------------------------

    for col_idx in range(1, n_cols):
        left_ax = axes[0, col_idx - 1]
        right_ax = axes[0, col_idx]

        x = (
            left_ax.get_position().x1
            + right_ax.get_position().x0
        ) / 2.0

        fig.add_artist(
            Line2D(
                [x, x],
                [0.01, 0.97],
                transform=fig.transFigure,
                color="black",
                linewidth=0.3,
            )
        )

    # -----------------------------------------------------------------------
    # Thin separators between raw / aligned rows
    # -----------------------------------------------------------------------

    for row_idx in range(1, n_rows):
        upper_ax = axes[row_idx - 1, 0]
        lower_ax = axes[row_idx, 0]

        y = (
            upper_ax.get_position().y0
            + lower_ax.get_position().y1
        ) / 2.0

        linewidth = 0.3

        # Slightly stronger separator between different views.
        if row_idx % len(ALIGNMENTS) == 0:
            linewidth = 0.8

        fig.add_artist(
            Line2D(
                [0.08, 0.995],
                [y, y],
                transform=fig.transFigure,
                color="black",
                linewidth=linewidth,
            )
        )

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------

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
    make_raw_vs_aligned_pcd_fig(
        sample_path=SAMPLE_PATH,
        out_path=OUT_PATH,
    )