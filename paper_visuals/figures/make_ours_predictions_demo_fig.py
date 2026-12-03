# make_ours_predictions_demo_fig.py

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patheffects as pe


viz_dir = Path("out/viz/DIODE-Indoor/51")

out_path = Path("out/figures/ours_predictions_demo.pdf")
out_path.parent.mkdir(parents=True, exist_ok=True)


panels = [
    (
        "RGB",
        viz_dir / "rgb.png",
    ),
    (
        "Depth",
        viz_dir / "z_depth_ours_standalone.png",
    ),
    (
        "Pixel instances",
        viz_dir / "pixel_inst_ours_standalone.png",
    ),
    (
        "Graph",
        viz_dir / "graph_view_00_ours_standalone.png",
    ),
    (
        "Horizontal connectivity",
        viz_dir / "horiz_pix_ours_standalone.png",
    ),
    (
        "Vertical connectivity",
        viz_dir / "verti_pix_ours_standalone.png",
    ),
    (
        "Point map",
        viz_dir / "pmap_view_00_ours_standalone.png",
    ),
    (
        "Mesh",
        viz_dir / "mesh_view_00_ours_standalone.png",
    ),
]


plt.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

fig, axes = plt.subplots(
    nrows=4,
    ncols=2,
    figsize=(6.8, 10.2),
)

for idx, (ax, (title, path)) in enumerate(zip(axes.flat, panels)):
    img = mpimg.imread(path)

    ax.imshow(img)

    letter = chr(ord("a") + idx)

    ax.text(
        0.95,
        0.99,
        f"({letter})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="white",
        fontsize=14,
        fontfamily="Nunito",
        fontweight="bold",
        path_effects=[
            pe.withStroke(
                linewidth=2.0,
                foreground="black",
            )
        ],
    )

    ax.axis("off")

fig.subplots_adjust(
    left=0.002,
    right=0.998,
    bottom=0.002,
    top=0.992,
    wspace=0.002,
    hspace=0.002,
)

fig.savefig(
    out_path,
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.002,
    dpi=600,
)

plt.close(fig)

print(f"Saved to {out_path}")