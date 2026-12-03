# make_depth_and_pcd_views_suppl_fig.py

from pathlib import Path
import subprocess

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METHODS_PART_1 = {
    "rgb": "Input / GT",
    "MoGe2": "MoGe2",
    "ours_enhancer_moge2": "OursEnhancer (MoGe2)",
    "ours_standalone": "OursStandalone",
    "MDA": "MDA",
    "PPD": "PPD",
}

METHODS_PART_2 = {
    "target": "GT",
    "DepthPro": "DepthPro",
    "ours_enhancer_depth_pro": "OursEnhancer (DepthPro)",
    "DAV3": "DAV3",
    "ours_enhancer_dav3": "OursEnhancer (DAV3)",
    "DAV2": "DAV2",
}

GRID_WSPACE = 0.02
GRID_HSPACE = 0.02

FULL_ROW_SCALE = 2.13

PCD_VIEW_INDICES = [
    0,
    1,
    2,
    3,
]


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------

SAMPLE_PATH = (
    Path("/mnt/hdd/pain_viz/viz")
    / "iBims-1"
    / "60"
)

OUT_DIR = Path("out") / "figures"

OUT_PATH_PART_1 = OUT_DIR / "depth_and_pcd_views_suppl_part_1.pdf"
OUT_PATH_PART_2 = OUT_DIR / "depth_and_pcd_views_suppl_part_2.pdf"


def get_depth_viz_path(
    sample_path: Path,
    method: str,
):
    if method == "rgb":
        return sample_path / "rgb.png"

    if method == "target":
        return sample_path / "z_depth_true.png"

    return sample_path / f"z_depth_{method}.png"


def get_pcd_method_name_candidates(
    method: str,
):
    if method in {"rgb", "target"}:
        return ["gt"]

    if method == "DepthPro":
        return [
            "DepthPro",
            "depth_pro",
        ]

    return [method]


def get_pcd_viz_path(
    sample_path: Path,
    method: str,
    view_idx: int,
):
    candidates = get_pcd_method_name_candidates(method)

    candidate_paths = [
        sample_path / f"view_{view_idx:02d}_{name}.png"
        for name in candidates
    ]

    for path in candidate_paths:
        if path.is_file():
            return path

    raise FileNotFoundError(
        "Could not find point-cloud visualization. "
        f"Tried: {candidate_paths}"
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
    top_left_method: str,
):
    top_viz = load_viz(
        get_depth_viz_path(
            sample_path=sample_path,
            method=top_left_method,
        )
    )

    H, W = top_viz.shape[:2]
    depth_row_ratio = FULL_ROW_SCALE * H / W

    pcd_row_ratios = []

    for view_idx in PCD_VIEW_INDICES:
        pcd_gt = load_viz(
            get_pcd_viz_path(
                sample_path=sample_path,
                method=top_left_method,
                view_idx=view_idx,
            )
        )

        pcd_H, pcd_W = pcd_gt.shape[:2]

        pcd_row_ratios.append(
            FULL_ROW_SCALE * pcd_H / pcd_W
        )

    return [
        depth_row_ratio,
        *pcd_row_ratios,
    ]


def make_depth_and_pcd_views_part(
    sample_path: Path,
    methods: dict,
    out_path: Path,
):
    sample_path = Path(sample_path)
    out_path = Path(out_path)

    top_left_method = next(iter(methods.keys()))

    n_cols = len(methods)
    n_rows = 1 + len(PCD_VIEW_INDICES)

    row_height_ratios = get_row_height_ratios(
        sample_path=sample_path,
        top_left_method=top_left_method,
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
    axes_grid = [
        [None] * n_cols
        for _ in range(n_rows)
    ]

    # -----------------------------------------------------------------------
    # Top row: RGB or GT depth
    # -----------------------------------------------------------------------

    for col_idx, method in enumerate(methods):
        viz_path = get_depth_viz_path(
            sample_path=sample_path,
            method=method,
        )

        viz = load_viz(viz_path)

        ax = fig.add_subplot(gs[0, col_idx])
        axes_grid[0][col_idx] = ax

        show_viz(
            ax=ax,
            viz=viz,
        )

    # -----------------------------------------------------------------------
    # Point-cloud rows
    # -----------------------------------------------------------------------

    for row_idx, view_idx in enumerate(
        PCD_VIEW_INDICES,
        start=1,
    ):
        for col_idx, method in enumerate(methods):
            viz_path = get_pcd_viz_path(
                sample_path=sample_path,
                method=method,
                view_idx=view_idx,
            )

            viz = load_viz(viz_path)

            ax = fig.add_subplot(gs[row_idx, col_idx])
            axes_grid[row_idx][col_idx] = ax

            show_viz(
                ax=ax,
                viz=viz,
            )

            if row_idx == n_rows - 1:
                bottom_axes.append(
                    (ax, methods[method])
                )

    fig.subplots_adjust(
        left=0.005,
        right=0.995,
        top=0.995,
        bottom=0.065,
    )

    fig.canvas.draw()

    # Vertical separators
    for col_idx in range(1, n_cols):
        left_ax = axes_grid[0][col_idx - 1]
        right_ax = axes_grid[0][col_idx]

        x = (
            left_ax.get_position().x1
            + right_ax.get_position().x0
        ) / 2.0

        fig.add_artist(
            Line2D(
                [x, x],
                [0.065, 0.995],
                transform=fig.transFigure,
                color="black",
                linewidth=0.3,
            )
        )

    # Horizontal separators
    for row_idx in range(1, n_rows):
        upper_ax = axes_grid[row_idx - 1][0]
        lower_ax = axes_grid[row_idx][0]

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

    # Bottom labels
    for ax, label in bottom_axes:
        pos = ax.get_position()
        center_x = (pos.x0 + pos.x1) / 2.0

        fig.text(
            center_x,
            0.025,
            label,
            ha="center",
            va="center",
            fontsize=13,
        )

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

    compressed_path.replace(out_path)

    plt.close(fig)

    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    make_depth_and_pcd_views_part(
        sample_path=SAMPLE_PATH,
        methods=METHODS_PART_1,
        out_path=OUT_PATH_PART_1,
    )

    make_depth_and_pcd_views_part(
        sample_path=SAMPLE_PATH,
        methods=METHODS_PART_2,
        out_path=OUT_PATH_PART_2,
    )