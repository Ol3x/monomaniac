# make_comparison_fig.py

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


METHODS_PART_1 = {
    "rgb": "RGB",
    "target": "GT",
    "ours_enhancer_moge2": "OursEnhancer (MoGe2)",
    "ours_standalone": "OursStandalone",
    "MDA": "MDA",
    "PPD": "PPD",
    "MoGe2": "MoGe2",
}

METHODS_PART_2 = {
    "rgb": "RGB",
    "target": "GT",
    "ours_enhancer_depth_pro": "OursEnhancer (DepthPro)",
    "ours_enhancer_dav3": "OursEnhancer (DAV3)",
    "DepthPro": "DepthPro",
    "DAV3": "DAV3",
    "DAV2": "DAV2",
}


def make_comparison_fig(
    ds_path,
    sample_indices,
    laplacian: bool,
    methods,
    part_name,
    file_prefix,
    viz_dir=Path("out") / "viz",
    out_dir=Path("out") / "fig",
):
    ds_name = Path(ds_path).name

    viz_path = Path(viz_dir) / ds_name
    out_path = Path(out_dir) / f"{file_prefix}{ds_name}_{part_name}.pdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    assert len(sample_indices) > 0

    n_cols = len(methods)
    n_rows = len(sample_indices) * (2 if laplacian else 1)

    first_img_path = (
        viz_path / f"{sample_indices[0]:02d}" / "z_depth_true.png"
    )
    first_img = mpimg.imread(first_img_path)

    H, W = first_img.shape[:2]
    aspect_ratio = H / W

    fig_width = 15
    fig_height = (fig_width / n_cols) * aspect_ratio * n_rows

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(fig_width, fig_height),
        squeeze=False,
    )

    for col, (method, label) in enumerate(methods.items()):
        axes[0, col].set_title(label, fontsize=13, pad=12)

    for sample_pos, sample_idx in enumerate(sample_indices):
        sample_path = viz_path / f"{sample_idx:02d}"

        for col, method in enumerate(methods):

            row = sample_pos * (2 if laplacian else 1)

            if method == "rgb":
                rgb_path = sample_path / "rgb.png"
                if not rgb_path.is_file():
                    raise FileNotFoundError(rgb_path)

                axes[row, col].imshow(
                    mpimg.imread(rgb_path),
                    interpolation="none",
                )

                if laplacian:
                    axes[row + 1, col].axis("off")

                continue

            if method == "target":
                depth_name = "z_depth_true.png"
                lplc_name = "z_depth_lplc_target.png"
            else:
                depth_name = f"z_depth_{method}.png"
                lplc_name = f"z_depth_lplc_{method}.png"

            # Depth
            depth_path = sample_path / depth_name
            if not depth_path.is_file():
                raise FileNotFoundError(depth_path)

            axes[row, col].imshow(
                mpimg.imread(depth_path),
                interpolation="none",
            )

            # Laplacian
            if laplacian:
                lplc_path = sample_path / lplc_name
                if not lplc_path.is_file():
                    raise FileNotFoundError(lplc_path)

                axes[row + 1, col].imshow(
                    mpimg.imread(lplc_path),
                    interpolation="none",
                )

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.subplots_adjust(
        left=0.005,
        right=0.995,
        top=0.97,
        bottom=0.01,
        wspace=0.02,
        hspace=0.02,
    )

    fig.savefig(
        out_path,
        format="pdf",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.05,
    )

    plt.close(fig)

    print(f"Saved figure: {out_path}")