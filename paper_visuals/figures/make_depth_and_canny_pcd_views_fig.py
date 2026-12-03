# make_depth_and_canny_pcd_views_fig.py

from pathlib import Path
import subprocess

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

GRID_WSPACE = 0.005
GRID_HSPACE = 0.04

METHODS = {
    "target": "Input & GT",
    "ours_standalone": "OursStandalone",
    "MDA": "MDA",
    "PPD": "PPD",
    "MoGe2": "MoGe2",
    "DepthPro": "DepthPro",
    "DAV3": "DAV3",
}

# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------

SAMPLE_PATH = (
    Path("out")
    / "viz"
    / "WMGStereo-Indoor"
    / "15"
)

OUT_PATH = (
    Path("out")
    / "figures"
    / "depth_and_canny_pcd_views.pdf"
)


def get_depth_viz_path(
    sample_path: Path,
    method: str,
):
    if method == "rgb":
        return sample_path / "rgb.png"

    if method == "target":
        return sample_path / "z_depth_true.png"

    return sample_path / f"z_depth_{method}.png"


def get_pcd_viz_path(
    sample_path: Path,
    method: str,
    view_idx: int,
):
    if method == "target":
        method_name = "gt"
    else:
        method_name = method

    return sample_path / f"view_{view_idx:02d}_{method_name}.png"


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


def show_text_cell(
    ax,
    text: str,
    fontsize: int = 15,
):
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
    )


def get_row_height_ratios(
    sample_path: Path,
):
    top_img = load_viz(
        get_depth_viz_path(
            sample_path=sample_path,
            method="rgb",
        )
    )

    view_img = load_viz(
        get_pcd_viz_path(
            sample_path=sample_path,
            method="target",
            view_idx=0,
        )
    )

    H_top, W_top = top_img.shape[:2]
    H_view, W_view = view_img.shape[:2]

    top_ratio = H_top / W_top
    view_ratio = H_view / W_view

    return [
        top_ratio,
        view_ratio,
        view_ratio,
    ]


def make_figure(
    sample_path: Path,
    out_path: Path,
):
    sample_path = Path(sample_path)
    out_path = Path(out_path)

    row_height_ratios = get_row_height_ratios(
        sample_path=sample_path,
    )

    row_methods = [
        ("target", "GT"),
        ("ours_standalone", "OursStandalone"),
        ("MDA", "MDA"),
        ("PPD", "PPD"),
        ("MoGe2", "MoGe2"),
        ("DepthPro", "DepthPro"),
        ("DAV3", "DAV3"),
    ]

    n_rows = len(row_methods)
    n_cols = 3

    fig = plt.figure(
        figsize=(10.0, 14.0),
    )

    gs = fig.add_gridspec(
        nrows=n_rows,
        ncols=n_cols,
        width_ratios=[1.0, 1.0, 1.0],
        wspace=GRID_WSPACE,
        hspace=GRID_HSPACE,
    )

    axes_grid = [
        [None] * n_cols
        for _ in range(n_rows)
    ]

    for row_idx, (method, method_label) in enumerate(row_methods):

        if method == "target":
            depth_viz = load_viz(
                sample_path / "rgb.png"
            )
        else:
            depth_viz = load_viz(
                sample_path / f"z_depth_{method}.png"
            )

        view_1_viz = load_viz(
            get_pcd_viz_path(
                sample_path=sample_path,
                method=method,
                view_idx=0,
            )
        )

        view_2_viz = load_viz(
            get_pcd_viz_path(
                sample_path=sample_path,
                method=method,
                view_idx=1,
            )
        )

        for col_idx, viz in enumerate(
            [
                depth_viz,
                view_1_viz,
                view_2_viz,
            ]
        ):
            ax = fig.add_subplot(
                gs[row_idx, col_idx]
            )

            axes_grid[row_idx][col_idx] = ax

            show_viz(
                ax=ax,
                viz=viz,
            )

        axes_grid[row_idx][0].text(
            -0.04,
            0.5,
            method_label,
            transform=axes_grid[row_idx][0].transAxes,
            rotation=0,
            ha="right",
            va="center",
            fontsize=16,
        )

    # -----------------------------------------------------------------------
    # Labels below all image cells
    # -----------------------------------------------------------------------

    labeled_axes = [
        (axes_grid[-1][0], "Input and predicted depths"),
        (axes_grid[-1][1], "View 1 (RGB colors)"),
        (axes_grid[-1][2], "View 2 (GT Canny points in red)"),
    ]

    for ax, label in labeled_axes:
        pos = ax.get_position()

        fig.text(
            (pos.x0 + pos.x1) / 2.0,
            pos.y0 - 0.006,
            label,
            ha="center",
            va="top",
            fontsize=13,
        )

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.subplots_adjust(
        top=1.0,
    )

    fig.savefig(
        out_path,
        format=out_path.suffix.lstrip("."),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.0,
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

    compressed_path.replace(out_path)

    plt.close(fig)

    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    make_figure(
        sample_path=SAMPLE_PATH,
        out_path=OUT_PATH,
    )