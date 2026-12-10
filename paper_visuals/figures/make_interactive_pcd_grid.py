# make_interactive_pcd_grid.py
from __future__ import annotations

import gzip
import json
import re
import shutil
import struct
from pathlib import Path

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VIZ_ROOT = Path("out") / "viz"

OUT_DIR = (
    Path("out")
    / "figures"
    / "interactive_pcd_grid"
)

DATA_DIR = OUT_DIR / "data"
HTML_PATH = OUT_DIR / "index.html"

PUBLIC_DATA_ROOT = (
    "https://huggingface.co/"
    "AlexandreOlech/monomaniac/resolve/main/"
    "interactive_pcd_grid/data"
)

# Selected samples from the qualitative visualizations in paper_visuals.
# Order determines the website tab order.
SAMPLES = [
    ("DIODE-Indoor", 51),
    ("WMGStereo-Indoor", 81),
    ("WMGStereo-Indoor", 15),
    ("iBims-1", 60),
    ("NYU-Depth-V2", 18),
    ("NYU-Depth-V2", 97),
]


# Order of methods in the interactive comparison.
METHODS = [
    {
        "key": "ours_standalone",
        "label": "OursStandalone",
        "aliases": [
            "ours_standalone",
            "oursstandalone",
        ],
    },
    {
        "key": "ours_enhancer_moge2",
        "label": "OursEnhancer (MoGe2)",
        "aliases": [
            "ours_enhancer_moge2",
            "oursenhancermoge2",
        ],
    },
    {
        "key": "moge2",
        "label": "MoGe2",
        "aliases": [
            "moge2",
            "moge_2",
        ],
    },
    {
        "key": "mda",
        "label": "MDA",
        "aliases": [
            "mda",
        ],
    },
    {
        "key": "ppd",
        "label": "PPD",
        "aliases": [
            "ppd",
        ],
    },
    {
        "key": "ours_enhancer_depth_pro",
        "label": "OursEnhancer (DepthPro)",
        "aliases": [
            "ours_enhancer_depth_pro",
            "ours_enhancer_depthpro",
            "oursenhancerdepthpro",
        ],
    },
    {
        "key": "depth_pro",
        "label": "DepthPro",
        "aliases": [
            "depth_pro",
            "depthpro",
        ],
    },
    {
        "key": "ours_enhancer_dav3",
        "label": "OursEnhancer (DAV3)",
        "aliases": [
            "ours_enhancer_dav3",
            "oursenhancerdav3",
        ],
    },
    {
        "key": "dav3",
        "label": "DAV3",
        "aliases": [
            "dav3",
        ],
    },
    {
        "key": "dav2",
        "label": "DAV2",
        "aliases": [
            "dav2",
        ],
    },
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def normalize_name(name: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "",
        name.lower(),
    )


def load_npz_array(path: Path) -> np.ndarray:
    with np.load(path) as archive:
        if "data" in archive:
            array = archive["data"]
        elif "arr_0" in archive:
            array = archive["arr_0"]
        else:
            key = next(iter(archive.keys()))
            array = archive[key]

    return np.asarray(array)


def squeeze_scalar_map(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)

    while (
        array.ndim > 2
        and array.shape[0] == 1
    ):
        array = array[0]

    if (
        array.ndim == 3
        and array.shape[-1] == 1
    ):
        array = array[..., 0]

    if array.ndim != 2:
        raise ValueError(
            f"Expected scalar HxW map, got {array.shape}"
        )

    return array


def squeeze_point_map(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)

    while (
        array.ndim > 3
        and array.shape[0] == 1
    ):
        array = array[0]

    if (
        array.ndim == 3
        and array.shape[-1] == 3
    ):
        return array

    if (
        array.ndim == 3
        and array.shape[0] == 3
    ):
        return np.moveaxis(
            array,
            0,
            -1,
        )

    raise ValueError(
        f"Expected HxWx3 point map, got {array.shape}"
    )


def load_rays(sample_dir: Path) -> np.ndarray | None:
    path = sample_dir / "rays.npz"

    if not path.is_file():
        return None

    try:
        return squeeze_point_map(
            load_npz_array(path)
        )
    except ValueError:
        return None


def load_valid(
    sample_dir: Path,
    shape: tuple[int, int],
) -> np.ndarray:
    path = sample_dir / "valid.npz"

    if not path.is_file():
        return np.ones(
            shape,
            dtype=bool,
        )

    valid = load_npz_array(path)

    while (
        valid.ndim > 2
        and valid.shape[0] == 1
    ):
        valid = valid[0]

    if (
        valid.ndim == 3
        and valid.shape[-1] == 1
    ):
        valid = valid[..., 0]

    if valid.shape != shape:
        return np.ones(
            shape,
            dtype=bool,
        )

    return valid.astype(bool)


def load_rgb(
    sample_dir: Path,
    shape: tuple[int, int],
) -> np.ndarray:
    rgb_path = sample_dir / "rgb.png"

    if not rgb_path.is_file():
        H, W = shape

        return np.full(
            (H, W, 3),
            200,
            dtype=np.uint8,
        )

    H, W = shape

    rgb = Image.open(
        rgb_path
    ).convert("RGB")

    if rgb.size != (W, H):
        rgb = rgb.resize(
            (W, H),
            Image.Resampling.BILINEAR,
        )

    return np.asarray(
        rgb,
        dtype=np.uint8,
    )


# ---------------------------------------------------------------------------
# Raw geometry discovery
# ---------------------------------------------------------------------------

def identify_method(
    filename: str,
) -> str | None:
    normalized = normalize_name(filename)

    # Explicit GT cases first.
    if any(
        token in normalized
        for token in [
            "pmapgt",
            "pointmapgt",
            "zdepthtrue",
            "edepthtrue",
            "zdepthtarget",
            "edepthtarget",
        ]
    ):
        return "gt"

    matches = []

    for method in METHODS:
        if method["key"] == "gt":
            continue

        for alias in method["aliases"]:
            alias_normalized = normalize_name(alias)

            if alias_normalized in normalized:
                matches.append(
                    (
                        len(alias_normalized),
                        method["key"],
                    )
                )

    if not matches:
        return None

    # Longest match prevents "moge2" from stealing
    # "ours_enhancer_moge2".
    matches.sort(
        reverse=True,
    )

    return matches[0][1]


def identify_geometry_kind(
    filename: str,
) -> str | None:
    normalized = normalize_name(filename)

    if (
        "pmap" in normalized
        or "pointmap" in normalized
    ):
        return "pmap"

    if (
        "zdepth" in normalized
        or "depthz" in normalized
    ):
        return "z_depth"

    if (
        "edepth" in normalized
        or "euclideandepth" in normalized
    ):
        return "e_depth"

    return None


def source_score(
    path: Path,
    kind: str,
) -> int:
    score = {
        "pmap": 300,
        "z_depth": 200,
        "e_depth": 100,
    }[kind]

    normalized = normalize_name(
        path.stem
    )

    if "aligned" in normalized:
        score += 10

    if "raw" in normalized:
        score -= 10

    return score


def discover_geometry_sources(
    sample_dir: Path,
):
    sources = {}

    if not sample_dir.is_dir():
        return sources

    for path in sorted(
        sample_dir.glob("*.npz")
    ):
        if path.name in {
            "rays.npz",
            "valid.npz",
        }:
            continue

        kind = identify_geometry_kind(
            path.name
        )

        if kind is None:
            continue

        method = identify_method(
            path.name
        )

        if method is None:
            continue

        candidate = {
            "path": path,
            "kind": kind,
            "score": source_score(
                path,
                kind,
            ),
        }

        previous = sources.get(
            method
        )

        if (
            previous is None
            or candidate["score"] > previous["score"]
        ):
            sources[method] = candidate

    return sources


# ---------------------------------------------------------------------------
# Geometry conversion
# ---------------------------------------------------------------------------

def depth_to_point_map(
    depth: np.ndarray,
    rays: np.ndarray,
    *,
    euclidean: bool,
) -> np.ndarray:
    depth = squeeze_scalar_map(
        depth
    )

    rays = squeeze_point_map(
        rays
    )

    if rays.shape[:2] != depth.shape:
        raise ValueError(
            "Depth/ray shape mismatch: "
            f"{depth.shape} vs {rays.shape}"
        )

    rays = rays.astype(
        np.float32
    )

    depth = depth.astype(
        np.float32
    )

    if euclidean:
        ray_norm = np.linalg.norm(
            rays,
            axis=-1,
            keepdims=True,
        )

        rays_unit = rays / np.maximum(
            ray_norm,
            1e-8,
        )

        return (
            rays_unit
            * depth[..., None]
        )

    ray_z = rays[..., 2]

    scale = depth / np.where(
        np.abs(ray_z) > 1e-8,
        ray_z,
        np.nan,
    )

    return (
        rays
        * scale[..., None]
    )


def load_point_map(
    source,
    rays: np.ndarray | None,
) -> np.ndarray:
    array = load_npz_array(
        source["path"]
    )

    if source["kind"] == "pmap":
        return squeeze_point_map(
            array
        ).astype(np.float32)

    if rays is None:
        raise RuntimeError(
            "Depth source found but rays.npz "
            f"is missing for {source['path']}"
        )

    if source["kind"] == "z_depth":
        return depth_to_point_map(
            array,
            rays,
            euclidean=False,
        )

    if source["kind"] == "e_depth":
        return depth_to_point_map(
            array,
            rays,
            euclidean=True,
        )

    raise ValueError(
        source["kind"]
    )


def normal_colors_from_map(
    point_map: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """
    Estimate camera-facing surface normals from an
    organized 3D point map and encode them as RGB.
    """
    p = point_map.astype(
        np.float32,
        copy=False,
    )

    p = np.where(
        valid[..., None],
        p,
        np.nan,
    )

    # Forward and backward horizontal differences.
    dx_forward = np.full_like(p, np.nan)
    dx_backward = np.full_like(p, np.nan)

    dx_forward[:, :-1] = (
        p[:, 1:] - p[:, :-1]
    )

    dx_backward[:, 1:] = (
        p[:, 1:] - p[:, :-1]
    )

    # Forward and backward vertical differences.
    dy_forward = np.full_like(p, np.nan)
    dy_backward = np.full_like(p, np.nan)

    dy_forward[:-1, :] = (
        p[1:, :] - p[:-1, :]
    )

    dy_backward[1:, :] = (
        p[1:, :] - p[:-1, :]
    )

    def shortest_difference(
        forward,
        backward,
    ):
        forward_length = np.sum(
            forward * forward,
            axis=-1,
        )

        backward_length = np.sum(
            backward * backward,
            axis=-1,
        )

        forward_length = np.where(
            np.isfinite(forward_length)
            & (forward_length > 0),
            forward_length,
            np.inf,
        )

        backward_length = np.where(
            np.isfinite(backward_length)
            & (backward_length > 0),
            backward_length,
            np.inf,
        )

        return np.where(
            (
                forward_length
                <= backward_length
            )[..., None],
            forward,
            backward,
        )

    tangent_x = shortest_difference(
        dx_forward,
        dx_backward,
    )

    tangent_y = shortest_difference(
        dy_forward,
        dy_backward,
    )

    # Surface normals.
    normals = np.cross(
        tangent_x,
        tangent_y,
    )

    lengths = np.linalg.norm(
        normals,
        axis=-1,
    )

    normal_valid = (
        valid
        & np.isfinite(normals).all(axis=-1)
        & np.isfinite(lengths)
        & (lengths > 1e-12)
    )

    normals = np.divide(
        normals,
        lengths[..., None],
        out=np.zeros_like(normals),
        where=normal_valid[..., None],
    )

    # Orient normals toward the original camera.
    facing_away = (
        normal_valid
        & (
            np.sum(normals * p, axis=-1)
            > 0
        )
    )

    normals[facing_away] *= -1.0

    # Encode unit normals from [-1, 1] to [0, 255].
    normal_colors = np.rint(
        np.clip(
            normals * 0.5 + 0.5,
            0.0,
            1.0,
        ) * 255.0
    ).astype(np.uint8)

    # Neutral gray where a normal cannot be estimated.
    normal_colors[~normal_valid] = 128

    return normal_colors


def point_cloud_from_map(
    point_map: np.ndarray,
    rgb: np.ndarray,
):
    finite = np.isfinite(
        point_map
    ).all(axis=-1)

    finite &= np.isfinite(
        point_map[..., 2]
    )

    finite &= (
        point_map[..., 2] > 0
    )

    normal_colors = normal_colors_from_map(
        point_map,
        finite,
    )

    points = point_map[
        finite
    ]

    colors = rgb[
        finite
    ]

    normal_colors = normal_colors[
        finite
    ]

    return (
        points.astype(np.float32),
        colors.astype(np.uint8),
        normal_colors.astype(np.uint8),
    )


def robust_center_and_radius(
    points: np.ndarray,
):
    center = np.median(
        points,
        axis=0,
    )

    distances = np.linalg.norm(
        points - center,
        axis=-1,
    )

    radius = float(
        np.percentile(
            distances,
            98,
        )
    )

    radius = max(
        radius,
        1e-3,
    )

    return (
        center.astype(np.float32),
        radius,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def build_row(
    dataset_name: str,
    sample_idx: int,
    row_idx: int,
):
    sample_dir = (
        VIZ_ROOT
        / dataset_name
        / f"{sample_idx:02d}"
    )

    row = {
        "dataset": dataset_name,
        "sample_idx": sample_idx,
        "sample_dir": str(sample_dir),
        "clouds": {},
    }

    if not sample_dir.is_dir():
        row["error"] = (
            f"Missing directory: {sample_dir}"
        )

        row["center"] = [
            0.0,
            0.0,
            0.0,
        ]

        row["radius"] = 1.0

        return row

    input_src = sample_dir / "rgb.png"
    input_filename = f"input_{row_idx:03d}.png"
    input_path = DATA_DIR / input_filename

    if not input_src.is_file():
        raise FileNotFoundError(input_src)

    shutil.copyfile(
        input_src,
        input_path,
    )

    row["input_file"] = (
        PUBLIC_DATA_ROOT
        + "/"
        + input_filename
    )

    sources = discover_geometry_sources(
        sample_dir
    )

    rays = load_rays(
        sample_dir
    )

    reference_points = None
    reference_point_map = None

    for method in METHODS:
        method_key = method["key"]

        source = sources.get(
            method_key
        )

        if source is None:
            continue

        try:
            point_map = load_point_map(
                source,
                rays,
            )

            H, W = point_map.shape[:2]

            rgb = load_rgb(
                sample_dir,
                (H, W),
            )

            points, colors, normal_colors = (
                point_cloud_from_map(
                    point_map,
                    rgb,
                )
            )

            if len(points) == 0:
                continue

            row["clouds"][
                method_key
            ] = {
                "positions": np.round(
                    points.reshape(-1),
                    decimals=5,
                ),
                "colors": colors.reshape(
                    -1
                ),
                "normal_colors": normal_colors.reshape(
                    -1
                ),
                "source": source[
                    "path"
                ].name,
            }

            if (
                method_key == "gt"
                or reference_points is None
            ):
                reference_points = points
                reference_point_map = point_map

        except Exception as exc:
            print(
                f"[WARN] "
                f"{dataset_name}/{sample_idx:02d} "
                f"{method_key}: {exc}"
            )

    if reference_points is None:
        row["center"] = [
            0.0,
            0.0,
            0.0,
        ]

        row["radius"] = 1.0

        if "error" not in row:
            row["error"] = (
                "No raw point-map/depth NPZ "
                "files were found."
            )

    else:
        center, radius = (
            robust_center_and_radius(
                reference_points
            )
        )

        # Focus on the foreground seats for DIODE-Indoor/51.
        if (
            dataset_name == "DIODE-Indoor"
            and sample_idx == 51
            and reference_point_map is not None
        ):
            H, W = reference_point_map.shape[:2]

            x0 = int(0.30 * W)
            x1 = int(0.70 * W)

            y0 = int(0.72 * H)
            y1 = int(0.95 * H)

            roi = reference_point_map[
                y0:y1,
                x0:x1,
            ]

            valid_roi = (
                np.isfinite(roi).all(axis=-1)
                & (roi[..., 2] > 0)
            )

            roi_points = roi[valid_roi]

            if len(roi_points) > 100:
                center = np.median(
                    roi_points,
                    axis=0,
                ).astype(np.float32)

                distances = np.linalg.norm(
                    roi_points - center,
                    axis=-1,
                )

                radius = max(
                    float(
                        np.percentile(
                            distances,
                            85,
                        )
                    ),
                    1e-3,
                )

        row["center"] = (
            center.tolist()
        )

        row["radius"] = radius

    print(
        f"[{row_idx + 1:02d}/{len(SAMPLES):02d}] "
        f"{dataset_name}/{sample_idx:02d}: "
        f"{len(row['clouds'])} clouds"
    )

    for method_key, cloud in (
        row["clouds"].items()
    ):
        print(
            f"    {method_key:<28} "
            f"{cloud['source']}"
        )

    return row


def write_binary_row(path: Path, row):
    metadata = {k: v for k, v in row.items() if k != "clouds"}
    metadata["clouds"] = {}
    chunks = []
    for key, cloud in row["clouds"].items():
        p = np.asarray(cloud["positions"], dtype="<f4").reshape(-1, 3)
        c = np.asarray(cloud["colors"], dtype=np.uint8).reshape(-1, 3)
        n = np.asarray(cloud["normal_colors"], dtype=np.uint8).reshape(-1, 3)
        bits = p.T.copy().view("<u4")
        delta = bits.copy()
        delta[:, 1:] = bits[:, 1:] - bits[:, :-1]
        chunks.extend((delta.view(np.uint8).reshape(-1, 4).T.tobytes(),
                       c.T.tobytes(), n.T.tobytes()))
        metadata["clouds"][key] = {"count": len(p), "source": cloud["source"]}
    header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=6) as file:
        file.write(struct.pack("<I", len(header)))
        file.write(header)
        for chunk in chunks:
            file.write(chunk)


def make_html(
    rows_meta,
):
    methods_json = json.dumps(
        [
            {
                "key": method["key"],
                "label": method["label"],
            }
            for method in METHODS
        ]
    )

    rows_json = json.dumps(
        rows_meta
    )

    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta
    name="viewport"
    content="width=device-width, initial-scale=1.0"
  >

  <title>Interactive point-cloud comparison</title>

  <style>
    :root {
      font-family: Arial, Helvetica, sans-serif;
      color: #1d1d1f;
      background: #ffffff;
    }

    * {
      box-sizing: border-box;
    }

    html,
    body {
      margin: 0;
      min-height: 100%;
    }

    body {
      overflow-x: hidden;
    }

    #page {
      position: relative;
      z-index: 1;
      width: 100%;
      max-width: 1800px;
      margin: 0 auto;
      padding: 8px 24px 0;
    }

    .title {
      margin: 0;
      font-size: 30px;
      font-weight: 700;
    }

    .instructions {
      margin: 10px 0 26px;
      color: #555555;
      font-size: 15px;
      line-height: 1.6;
      max-width: 1000px;
    }

    .scene-selection-heading {
      margin-bottom: 12px;
    }

    .scene-selection-heading h2 {
      margin: 0 0 5px;
      font-size: 19px;
      font-weight: 700;
      color: #292d33;
    }

    .scene-selection-heading p {
      margin: 0;
      font-size: 13px;
      line-height: 1.5;
      color: #666666;
    }

    .scene-selection-box {
      display: flex;
      flex-direction: column;
      align-items: stretch;
      gap: 10px;
      width: 100%;
      margin-bottom: 16px;
      padding: 12px;
      background: #f5f6f8;
      border: 1px solid #e1e4e8;
      border-radius: 6px;
    }

    .scene-selection-label {
      display: block;
      flex: 0 0 120px;
      font-size: 14px;
      font-weight: 700;
      text-align: left;
      color: #292d33;
    }

    .control-row {
      display: flex;
      align-items: center;
      gap: 12px;
      width: 100%;
    }

    #sample-tabs {
      display: flex;
      flex-wrap: wrap;
      justify-content: flex-start;
      gap: 8px;
    }

    .interaction-guide {
      display: flex;
      flex-direction: column;
      align-items: stretch;
      justify-content: flex-start;
      gap: 12px;
      padding: 12px;
      margin-top: 16px;
      background: #f5f6f8;
      border: 1px solid #e1e4e8;
      border-radius: 6px;
    }

    .interaction-hint {
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 14px;
      color: #292d33;
    }

    .scene-selection-label,
    .color-mode-label {
      font-size: 14px;
    }

    .interaction-symbol {
      display: flex;
      align-items: center;
      justify-content: center;
      width: 36px;
      height: 36px;
      flex-shrink: 0;
      border: 1px solid #d5d9de;
      border-radius: 6px;
      background: #ffffff;
      font-size: 25px;
      font-weight: 600;
    }

    .interaction-description {
      display: block;
      margin-top: 3px;
      font-size: 12px;
      color: #666666;
    }

    .touch-instruction,
    .touch-zoom-controls {
      display: none;
    }

    @media (hover: none), (pointer: coarse) {
      .desktop-instruction {
        display: none;
      }

      .touch-instruction {
        display: inline;
      }

      .touch-zoom-controls {
        display: flex;
        justify-content: center;
        gap: 8px;
      }

      .touch-zoom-controls .sample-tab {
        min-width: 48px;
        min-height: 44px;
        padding: 6px 16px;
        font-size: 20px;
      }
    }

    .sample-tab {
      appearance: none;
      border: 1px solid #cdd2d8;
      border-radius: 6px;
      background: #ffffff;
      color: #333333;
      padding: 12px 20px;
      font-family: inherit;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      transition:
        background 120ms,
        color 120ms,
        border-color 120ms,
        box-shadow 120ms,
        transform 120ms;
    }

    .sample-tab:hover {
      background: #eef3f8;
      border-color: #829dbb;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
      transform: translateY(-1px);
    }

    .sample-tab.active {
      background: #292d33;
      border-color: #292d33;
      color: #ffffff;
      box-shadow: 0 2px 5px rgba(0, 0, 0, 0.12);
    }

    .sample-tab:focus-visible {
      outline: 2px solid #608ac0;
      outline-offset: 3px;
    }

    .color-mode-controls {
      display: flex;
      align-items: center;
      gap: 12px;
      width: 100%;
    }

    .color-mode-controls[hidden] {
      display: none;
    }

    .color-mode-label {
      display: block;
      flex: 0 0 120px;
      font-size: 14px;
      font-weight: 700;
      text-align: left;
      color: #292d33;
    }

    .color-mode-description {
      margin: 0;
      font-size: clamp(10px, 0.9vw, 12px);
      line-height: 1.5;
      color: #666666;
      text-align: center;
    }

    .color-mode-buttons {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .color-mode-controls .sample-tab {
      padding: 12px 20px;
      font-size: 14px;
      text-align: center;
    }

    .color-mode-explanation {
      margin: 0;
      font-size: clamp(10px, 0.9vw, 12px);
      line-height: 1.6;
      color: #555555;
    }

    #grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr);
    }

    .sample-section {
      min-width: 0;
      padding-bottom: 0;
    }

    .sample-section[hidden] {
      display: none !important;
    }

    .sample-label {
      margin: 0 0 14px;
      font-size: 18px;
      font-weight: 700;
      line-height: 1.3;
    }

    .sample-grid {
      display: grid;
      grid-template-columns:
        repeat(6, minmax(0, 1fr));
      column-gap: 10px;
      row-gap: 14px;
      align-items: stretch;
    }

    .method-panel {
      display: flex;
      flex-direction: column;
      min-width: 0;
      gap: 6px;
    }

    .method-header {
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 36px;
      padding: 4px 2px;
      font-size: clamp(10px, 1.05vw, 14px);
      font-weight: 700;
      text-align: center;
      overflow-wrap: anywhere;
      background: #ffffff;
    }

    .pcd-cell {
      position: relative;
      width: 100%;
      min-width: 0;
      aspect-ratio: 1.08;
      overflow: hidden;
      background: #ffffff;
      border-radius: 3px;
      cursor: grab;
      touch-action: pan-y;
      user-select: none;
    }

    /* Dark background for WMG-Stereo I & II, iBims-1 and NYUv2 II. */
    #sample-panel-1 .pcd-cell,
    #sample-panel-2 .pcd-cell,
    #sample-panel-3 .pcd-cell,
    #sample-panel-5 .pcd-cell {
      background: #24282e;
    }

    #grid .pcd-cell .status {
      color: #666666;
    }

    #sample-panel-1 .pcd-cell .status,
    #sample-panel-2 .pcd-cell .status,
    #sample-panel-3 .pcd-cell .status,
    #sample-panel-5 .pcd-cell .status {
      color: #c5cad1;
    }

    .input-panel {
      grid-column: 1;
      grid-row: 1 / span 2;

      display: flex;
      flex-direction: column;
      min-width: 0;
      gap: 6px;
    }

    .input-cell {
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      flex: 0 0 auto;
      width: 100%;
      min-width: 0;
      overflow: hidden;
      background: #ffffff;
      border-radius: 3px;
    }

    .input-cell img {
      display: block;
      width: 100%;
      height: auto;
      object-fit: contain;
    }

    .pcd-cell:active {
      cursor: grabbing;
    }

    .pcd-cell .status {
      position: absolute;
      inset: 0;
      z-index: 3;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 15px;
      color: #c5cad1;
      font-size: 12px;
      text-align: center;
      pointer-events: none;
    }

    .pcd-cell.loaded .status {
      display: none;
    }

    .pcd-cell.missing .status {
      display: flex;
    }

    #three-canvas {
      position: absolute;
      top: 0;
      left: 0;
      z-index: 2;
      width: 100%;
      height: 1px;
      pointer-events: none;
    }

    .title,
    .instructions,
    .sample-label,
    .method-header {
      position: relative;
      z-index: 4;
    }

    @media (max-width: 1100px) {
      #page {
        padding: 12px 12px 16px;
      }

      .sample-grid {
        grid-template-columns:
          repeat(3, minmax(0, 1fr));
        column-gap: 10px;
        row-gap: 14px;
      }

      .sample-label {
        font-size: 16px;
      }

      .method-header {
        min-height: 44px;
        font-size: 13px;
      }

      .interaction-guide {
        gap: 8px;
        padding: 8px;
      }
    }

    @media (max-width: 700px) {
      #page {
        padding: 8px 4px 16px;
      }

      .sample-grid {
        grid-template-columns:
          repeat(2, minmax(0, 1fr));
        column-gap: 8px;
        row-gap: 12px;
      }

      .input-panel {
        grid-column: 1 / -1;
        grid-row: auto;
      }

      .input-cell {
        max-width: 360px;
        margin: 0 auto;
      }

      .method-header {
        font-size: 12px;
        min-height: 44px;
      }

      .sample-label {
        font-size: 14px;
      }

      .scene-selection-box {
        padding: 10px;
      }

      .control-row,
      .color-mode-controls {
        flex-direction: column;
        align-items: flex-start;
        gap: 8px;
      }

      .scene-selection-label,
      .color-mode-label {
        flex: 0 0 auto;
      }

      .sample-tab,
      .color-mode-controls .sample-tab {
        padding: 9px 12px;
        font-size: 12px;
      }

      .interaction-guide {
        margin-top: 6px;
      }

      .interaction-hint {
        font-size: 12px;
      }

      .interaction-symbol {
        width: 28px;
        height: 28px;
        font-size: 20px;
      }
    }

    @media (max-width: 340px) {
      .sample-grid {
        grid-template-columns: minmax(0, 1fr);
      }
    }
  </style>
</head>

<body>
  <canvas id="three-canvas"></canvas>

  <div id="page">
    <div class="scene-selection-box">
      <div class="control-row">
        <div class="scene-selection-label">
          Select a scene
        </div>

        <nav
          id="sample-tabs"
          role="tablist"
          aria-label="Select a scene"
        ></nav>
      </div>

      <div id="color-controls-container"></div>
    </div>

    <template id="interaction-guide-template">
      <div class="interaction-guide">
        <div class="interaction-hint">
          <span class="interaction-symbol">↻</span>
          <span>
            <strong class="desktop-instruction">Click and drag a point cloud to rotate</strong>
            <strong class="touch-instruction">Double-tap a point cloud and drag to rotate. Use the +/− buttons to zoom.</strong>
          </span>
        </div>

        <div class="interaction-hint desktop-instruction">
          <span class="interaction-symbol">🔍</span>
          <span>
            <strong>Scroll on a point cloud to zoom</strong>
          </span>
        </div>

        <div class="touch-zoom-controls">
          <button type="button" class="sample-tab" data-zoom="out" aria-label="Zoom out">−</button>
          <button type="button" class="sample-tab" data-zoom="in" aria-label="Zoom in">+</button>
        </div>
      </div>
    </template>

    <div id="grid"></div>
  </div>

  <script type="module">
    import * as THREE from
      "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";

    const METHODS = VAR_METHODS;
    const ROWS = VAR_ROWS;

    const canvas =
      document.getElementById("three-canvas");

    const grid =
      document.getElementById("grid");

    const renderer =
      new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: true,
      });

    renderer.setPixelRatio(
      Math.min(
        window.devicePixelRatio || 1,
        2,
      )
    );

    renderer.autoClear = false;

    const rowStates =
      new Map();

    const cellMap =
      new Map();

    const sampleTabs =
      document.getElementById("sample-tabs");

    const sampleSections = new Map();
    const tabButtons = new Map();

    // Initial point-color mode for each sample.
    // Accepted values: "rgb" or "normals".
    const initialColorModes = {
      "DIODE-Indoor/51": "rgb",
      "WMGStereo-Indoor/81": "normals",
      "WMGStereo-Indoor/15": "rgb",
      "iBims-1/60": "normals",
      "NYU-Depth-V2/18": "normals",
      "NYU-Depth-V2/97": "rgb",
    };

    // Remember each sample's currently selected mode.
    const rowColorModes = new Map();

    let activeRowIndex = 0;
    let renderDirty = true;

    const sampleLabels = {
      "DIODE-Indoor/51": "DIODE-Indoor",
      "WMGStereo-Indoor/81": "WMG-Stereo I",
      "WMGStereo-Indoor/15": "WMG-Stereo II",
      "iBims-1/60": "iBims-1",
      "NYU-Depth-V2/18": "NYUv2 I",
      "NYU-Depth-V2/97": "NYUv2 II",
    };

    function selectSample(rowIndex) {
      activeRowIndex = rowIndex;

      for (const [index, section] of sampleSections) {
        section.hidden =
          index !== rowIndex;
      }

      document.querySelectorAll(
        "#color-controls-container .color-mode-controls"
      ).forEach(
        controls => {
          controls.hidden =
            Number(controls.dataset.row) !== rowIndex;
        }
      );

      for (const [index, button] of tabButtons) {
        const active =
          index === rowIndex;

        button.classList.toggle(
          "active",
          active
        );

        button.setAttribute(
          "aria-selected",
          String(active)
        );

        button.tabIndex =
          active ? 0 : -1;
      }

      renderDirty = true;

      // Already-loaded samples retain their camera state.
      loadRow(rowIndex);
    }

    function makeGrid() {
      ROWS.forEach(
        (row, rowIndex) => {
          const sampleKey =
            `${row.dataset}/${row.sample_idx}`;

          const sampleLabel =
            sampleLabels[sampleKey] ?? row.dataset;

          // Sample selection tab.
          const tab =
            document.createElement("button");

          tab.type = "button";
          tab.className = "sample-tab";
          tab.textContent = sampleLabel;
          tab.id = `sample-tab-${rowIndex}`;

          tab.setAttribute("role", "tab");

          tab.setAttribute(
            "aria-controls",
            `sample-panel-${rowIndex}`
          );

          tab.addEventListener(
            "click",
            () => selectSample(rowIndex)
          );

          tab.addEventListener(
            "keydown",
            event => {
              let nextIndex = rowIndex;

              if (event.key === "ArrowRight") {
                nextIndex =
                  (rowIndex + 1) % ROWS.length;
              }
              else if (event.key === "ArrowLeft") {
                nextIndex =
                  (rowIndex - 1 + ROWS.length)
                  % ROWS.length;
              }
              else if (event.key === "Home") {
                nextIndex = 0;
              }
              else if (event.key === "End") {
                nextIndex = ROWS.length - 1;
              }
              else {
                return;
              }

              event.preventDefault();

              selectSample(nextIndex);
              tabButtons.get(nextIndex).focus();
            }
          );

          sampleTabs.appendChild(tab);
          tabButtons.set(rowIndex, tab);

          // Hidden until this sample is selected.
          const rowElement =
            document.createElement("section");

          rowElement.className =
            "sample-section";

          rowElement.id =
            `sample-panel-${rowIndex}`;

          rowElement.dataset.row =
            rowIndex;

          rowElement.hidden = true;

          rowElement.setAttribute(
            "role",
            "tabpanel"
          );

          rowElement.setAttribute(
            "aria-labelledby",
            tab.id
          );

          // Point-color mode for this sample.
          const initialMode =
            initialColorModes[sampleKey] ?? "rgb";

          rowColorModes.set(
            rowIndex,
            initialMode
          );

          const colorControls =
            document.createElement("div");

          colorControls.className =
            "color-mode-controls";

          colorControls.setAttribute(
            "role",
            "group"
          );

          colorControls.setAttribute(
            "aria-label",
            "Point-cloud color mode"
          );

          const colorLabel =
            document.createElement("span");

          colorLabel.className =
            "color-mode-label";

          colorLabel.textContent =
            "Set point color";

          colorControls.appendChild(
            colorLabel
          );

          const colorButtonRow =
            document.createElement("div");

          colorButtonRow.className =
            "color-mode-buttons";

          colorControls.appendChild(
            colorButtonRow
          );

          const colorButtons =
            new Map();

          function setColorMode(mode) {
            rowColorModes.set(
              rowIndex,
              mode
            );

            // Exactly one button remains active.
            for (
              const [buttonMode, button]
              of colorButtons
            ) {
              const active =
                buttonMode === mode;

              button.classList.toggle(
                "active",
                active
              );

              button.setAttribute(
                "aria-pressed",
                String(active)
              );
            }

            // Update every loaded cloud of this sample.
            const state =
              rowStates.get(rowIndex);

            if (
              state
              && !state.loading
              && state.scenes
            ) {
              for (
                const pointScene
                of state.scenes.values()
              ) {
                pointScene.material.uniforms
                  .uUseNormals.value =
                    mode === "normals"
                      ? 1.0
                      : 0.0;
              }
            }

            renderDirty = true;
          }

          for (
            const [mode, label]
            of [
              ["rgb", "RGB"],
              ["normals", "Normals"],
            ]
          ) {
            const button =
              document.createElement("button");

            button.type = "button";
            button.className = "sample-tab";
            button.textContent = label;

            button.addEventListener(
              "click",
              () => setColorMode(mode)
            );

            colorButtons.set(
              mode,
              button
            );

            colorButtonRow.appendChild(
              button
            );
          }

          setColorMode(initialMode);

          // Two-row layout.
          const sampleGrid =
            document.createElement("div");

          sampleGrid.className =
            "sample-grid";

          // Input image spanning both rows.
          const inputPanel =
            document.createElement("div");

          inputPanel.className =
            "input-panel";

          const inputHeader =
            document.createElement("div");

          inputHeader.className =
            "method-header";

          inputHeader.textContent =
            "Input";

          inputPanel.appendChild(inputHeader);

          const inputCell =
            document.createElement("div");

          inputCell.className =
            "input-cell";

          const inputImage =
            document.createElement("img");

          inputImage.src =
            row.input_file;

          inputImage.alt =
            `${sampleLabel} input`;

          inputImage.loading =
            "lazy";

          inputCell.appendChild(inputImage);
          inputPanel.appendChild(inputCell);

          // RGB / Normals controls in the shared top box.
          colorControls.dataset.row = rowIndex;
          colorControls.hidden = true;

          document.getElementById(
            "color-controls-container"
          ).appendChild(colorControls);

          // Interaction guide below the input image.
          const interactionGuide =
            document.getElementById(
              "interaction-guide-template"
            ).content.cloneNode(true);

          interactionGuide.querySelectorAll(
            "[data-zoom]"
          ).forEach(
            button => {
              button.addEventListener(
                "click",
                () => {
                  const state =
                    rowStates.get(rowIndex);

                  if (
                    !state ||
                    state.loading ||
                    !state.camera
                  ) {
                    return;
                  }

                  state.distance *=
                    button.dataset.zoom === "in"
                      ? 0.8
                      : 1.25;

                  state.distance =
                    Math.max(
                      state.radius * 0.25,
                      Math.min(
                        state.radius * 20,
                        state.distance,
                      )
                    );

                  updateCamera(state);
                }
              );
            }
          );

          inputPanel.appendChild(interactionGuide);

          sampleGrid.appendChild(inputPanel);

          // Ten methods, arranged by the responsive CSS grid.
          METHODS.forEach(
            (method) => {
              const panel =
                document.createElement("div");

              panel.className =
                "method-panel";

              const methodHeader =
                document.createElement("div");

              methodHeader.className =
                "method-header";

              methodHeader.textContent =
                method.label;

              panel.appendChild(methodHeader);

              const cell =
                document.createElement("div");

              cell.className =
                "pcd-cell";

              cell.dataset.row =
                rowIndex;

              cell.dataset.method =
                method.key;

              const status =
                document.createElement("div");

              status.className =
                "status";

              status.textContent =
                "Loading…";

              cell.appendChild(status);
              panel.appendChild(cell);
              sampleGrid.appendChild(panel);

              cellMap.set(
                `${rowIndex}:${method.key}`,
                cell
              );

              installInteraction(
                cell,
                rowIndex
              );
            }
          );

          rowElement.appendChild(sampleGrid);
          grid.appendChild(rowElement);

          sampleSections.set(
            rowIndex,
            rowElement
          );
        }
      );

      // DIODE-Indoor is the default active sample.
      if (ROWS.length > 0) {
        selectSample(0);
      }
    }

    async function readBinaryRow(url) {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
      const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
      const buffer = await new Response(stream).arrayBuffer();
      const bytes = new Uint8Array(buffer);
      const headerLength = new DataView(buffer).getUint32(0, true);
      const row = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + headerLength)));
      let offset = 4 + headerLength;
      for (const cloud of Object.values(row.clouds)) {
        const n = cloud.count;
        const m = 3 * n;
        if (offset + 18 * n > bytes.length) throw new Error("Truncated cloud");
        const positions = new Float32Array(m);
        const bits = new Uint32Array(positions.buffer);
        const colors = new Uint8Array(m);
        const normals = new Uint8Array(m);
        for (let axis = 0; axis < 3; axis++) {
          let previous = 0;
          for (let i = 0; i < n; i++) {
            const j = axis * n + i;
            const delta = (bytes[offset + j] | (bytes[offset + m + j] << 8) |
              (bytes[offset + 2*m + j] << 16) | (bytes[offset + 3*m + j] << 24)) >>> 0;
            previous = (previous + delta) >>> 0;
            bits[3*i + axis] = previous;
            colors[3*i + axis] = bytes[offset + 4*m + j];
            normals[3*i + axis] = bytes[offset + 5*m + j];
          }
        }
        offset += 6*m;
        cloud.positions = positions;
        cloud.colors = colors;
        cloud.normal_colors = normals;
      }
      if (offset !== bytes.length) throw new Error("Invalid binary row length");
      return row;
    }

    function createCameraState(
      row
    ) {
      const zoomOverrides = {
        "WMGStereo-Indoor/81": 1.4,
        "WMGStereo-Indoor/15": 1.2,
        "DIODE-Indoor/51": 3.5,
        "iBims-1/60": 0.8,
        "NYU-Depth-V2/97": 1.2,
      };

      // Initial camera orientation in degrees.
      // Azimuth: horizontal orbit around the scene.
      // Elevation: positive values place the camera above
      // the rotation center (the project's Y axis points down).
      const viewOverrides = {
        "DIODE-Indoor/51": {
          azimuth: 25,
          elevation: 28,
        },
        "WMGStereo-Indoor/81": {
          azimuth: -7,
          elevation: 12,
        },
        "WMGStereo-Indoor/15": {
          azimuth: 20,
          elevation: 12,
        },
        "iBims-1/60": {
          azimuth: 20,
          elevation: 12,
        },
        "NYU-Depth-V2/18": {
          azimuth: 20,
          elevation: 12,
        },
        "NYU-Depth-V2/97": {
          azimuth: -20,
          elevation: 14,
        },
      };

      const sampleKey =
        `${row.dataset}/${row.sample_idx}`;

      const distanceMultiplier =
        zoomOverrides[sampleKey] ?? 2.0;

      const view =
        viewOverrides[sampleKey] ?? {
          azimuth: 20,
          elevation: 12,
        };

      const radius =
        Math.max(
          row.radius,
          1e-3,
        );

      const degToRad =
        Math.PI / 180.0;

      return {
        center:
          new THREE.Vector3(
            ...row.center
          ),

        radius:
          radius,

        theta:
          view.azimuth * degToRad,

        phi:
          Math.PI / 2.0
          + view.elevation * degToRad,

        distance:
          Math.max(
            radius * distanceMultiplier,
            1e-2,
          ),
      };
    }

    function makeCamera(
      rowState
    ) {
      const camera =
        new THREE.PerspectiveCamera(
          45,
          1,
          Math.max(
            rowState.radius * 0.001,
            1e-5,
          ),
          Math.max(
            rowState.radius * 50,
            100,
          ),
        );

      // Camera coordinate convention in this project:
      // x right, y down, z forward.
      camera.up.set(
        0,
        -1,
        0,
      );

      return camera;
    }

    function updateCamera(
      state
    ) {
      const {
        camera,
        center,
        theta,
        phi,
        distance,
      } = state;

      const sinPhi =
        Math.sin(phi);

      camera.position.set(
        center.x
          + distance
          * sinPhi
          * Math.sin(theta),

        center.y
          + distance
          * Math.cos(phi),

        center.z
          - distance
          * sinPhi
          * Math.cos(theta),
      );

      camera.lookAt(
        center
      );

      camera.updateMatrixWorld();

      // Redraw after loading, rotation or zoom.
      renderDirty = true;
    }

    // Identical rendering parameters for all methods.
    const POINT_MIN_SIZE = 1.8;
    const POINT_MAX_SIZE = 4.5;
    const POINT_WORLD_SCALE = 0.004;

    function createPointScene(
      row,
      cloud
    ) {
      const scene =
        new THREE.Scene();

      const geometry =
        new THREE.BufferGeometry();

      const positions = cloud.positions;

      const colorBytes = cloud.colors;

      const normalColorBytes = cloud.normal_colors;

      geometry.setAttribute(
        "position",
        new THREE.BufferAttribute(
          positions,
          3
        )
      );

      // Normalized uint8 RGB: less GPU memory than float RGB.
      geometry.setAttribute(
        "color",
        new THREE.BufferAttribute(
          colorBytes,
          3,
          true
        )
      );

      // Alternative surface-normal colors.
      geometry.setAttribute(
        "normalColor",
        new THREE.BufferAttribute(
          normalColorBytes,
          3,
          true
        )
      );

      const material =
        new THREE.ShaderMaterial({
          vertexColors: true,

          depthTest: true,
          depthWrite: true,
          transparent: false,

          uniforms: {
            uUseNormals: {
              value: 0.0,
            },

            uWorldSize: {
              value: Math.max(
                row.radius * POINT_WORLD_SCALE,
                0.001
              ),
            },

            uViewportHeight: {
              value: 240.0,
            },

            uPixelRatio: {
              value: renderer.getPixelRatio(),
            },

            uMinSize: {
              value: POINT_MIN_SIZE,
            },

            uMaxSize: {
              value: POINT_MAX_SIZE,
            },
          },

          vertexShader: `
            uniform float uWorldSize;
            uniform float uViewportHeight;
            uniform float uPixelRatio;
            uniform float uMinSize;
            uniform float uMaxSize;
            uniform float uUseNormals;

            attribute vec3 normalColor;

            varying vec3 vPointColor;

            void main() {
              vPointColor = mix(
                color,
                normalColor,
                uUseNormals
              );

              vec4 viewPosition =
                modelViewMatrix
                * vec4(position, 1.0);

              gl_Position =
                projectionMatrix * viewPosition;

              float depth =
                max(-viewPosition.z, 0.00001);

              float projectedSize =
                uWorldSize
                * 0.5
                * uViewportHeight
                * projectionMatrix[1][1]
                / depth;

              gl_PointSize = clamp(
                projectedSize,
                uMinSize * uPixelRatio,
                uMaxSize * uPixelRatio
              );
            }
          `,

          fragmentShader: `
            varying vec3 vPointColor;

            void main() {
              vec2 p =
                gl_PointCoord * 2.0 - 1.0;

              // Circular rather than square point sprites.
              if (dot(p, p) > 1.0) {
                discard;
              }

              gl_FragColor =
                vec4(vPointColor, 1.0);
            }
          `,
        });

      const points =
        new THREE.Points(
          geometry,
          material
        );

      scene.add(points);

      return {
        scene,
        geometry,
        material,
      };
    }

    async function loadRow(
      rowIndex
    ) {
      if (
        rowStates.has(
          rowIndex
        )
      ) {
        return;
      }

      // Reserve immediately to prevent duplicate fetches.
      rowStates.set(
        rowIndex,
        {
          loading: true,
        }
      );

      try {
        const row =
          await readBinaryRow(
            ROWS[rowIndex].file
          );

        const cameraState =
          createCameraState(
            row
          );

        const camera =
          makeCamera(
            cameraState
          );

        const state = {
          ...cameraState,
          camera,
          scenes:
            new Map(),
          loading:
            false,
        };

        for (
          const method
          of METHODS
        ) {
          const cell =
            cellMap.get(
              `${rowIndex}:${method.key}`
            );

          const cloud =
            row.clouds[
              method.key
            ];

          if (!cloud) {
            cell.classList.add(
              "missing"
            );

            cell.querySelector(
              ".status"
            ).textContent =
              "Not available";

            continue;
          }

          const pointScene =
            createPointScene(
              row,
              cloud
            );

          const colorMode =
            rowColorModes.get(rowIndex)
            ?? "rgb";

          pointScene.material.uniforms
            .uUseNormals.value =
              colorMode === "normals"
                ? 1.0
                : 0.0;

          state.scenes.set(
            method.key,
            pointScene
          );

          cell.classList.add(
            "loaded"
          );
        }

        rowStates.set(
          rowIndex,
          state
        );

        updateCamera(
          state
        );

        // Preload the remaining scenes on desktop devices.
        const shouldPreload =
          window.matchMedia(
            "(min-width: 1101px) and (hover: hover) and (pointer: fine)"
          ).matches;

        if (
          rowIndex === 0 &&
          shouldPreload
        ) {
          setTimeout(async () => {
            for (let i = 1; i < ROWS.length; i++) {
              await loadRow(i);
            }
          }, 100);
        }
      }
      catch (error) {
        console.error(
          error
        );

        for (
          const method
          of METHODS
        ) {
          const cell =
            cellMap.get(
              `${rowIndex}:${method.key}`
            );

          cell.classList.add(
            "missing"
          );

          cell.querySelector(
            ".status"
          ).textContent =
            "Could not load row";
        }
      }
    }

    function observeRow(
      rowElement,
      rowIndex
    ) {
      const observer =
        new IntersectionObserver(
          entries => {
            if (
              entries.some(
                entry =>
                  entry.isIntersecting
              )
            ) {
              loadRow(
                rowIndex
              );

              observer.disconnect();
            }
          },
          {
            rootMargin:
              "600px 0px",
          }
        );

      observer.observe(
        rowElement
      );
    }

    let dragState =
      null;

    function installInteraction(
      cell,
      rowIndex
    ) {
      cell.addEventListener(
        "pointerdown",
        event => {
          const rowState =
            rowStates.get(
              rowIndex
            );

          if (
            !rowState
            || rowState.loading
          ) {
            return;
          }

          cell.setPointerCapture(
            event.pointerId
          );

          dragState = {
            pointerId:
              event.pointerId,

            rowIndex,

            x:
              event.clientX,

            y:
              event.clientY,
          };
        }
      );

      cell.addEventListener(
        "pointermove",
        event => {
          if (
            !dragState
            || dragState.pointerId
              !== event.pointerId
            || dragState.rowIndex
              !== rowIndex
          ) {
            return;
          }

          const state =
            rowStates.get(
              rowIndex
            );

          const dx =
            event.clientX
            - dragState.x;

          const dy =
            event.clientY
            - dragState.y;

          dragState.x =
            event.clientX;

          dragState.y =
            event.clientY;

          state.theta -=
            dx * 0.008;

          state.phi +=
            dy * 0.008;

          state.phi =
            Math.max(
              0.05,
              Math.min(
                Math.PI - 0.05,
                state.phi,
              )
            );

          updateCamera(
            state
          );
        }
      );

      function endDrag(
        event
      ) {
        if (
          dragState
          && dragState.pointerId
            === event.pointerId
        ) {
          dragState =
            null;
        }
      }

      cell.addEventListener(
        "pointerup",
        endDrag
      );

      cell.addEventListener(
        "pointercancel",
        endDrag
      );

      cell.addEventListener(
        "wheel",
        event => {
          const state =
            rowStates.get(
              rowIndex
            );

          if (
            !state
            || state.loading
          ) {
            return;
          }

          event.preventDefault();

          state.distance *=
            Math.exp(
              event.deltaY
              * 0.001
            );

          state.distance =
            Math.max(
              state.radius * 0.25,
              Math.min(
                state.radius * 20,
                state.distance,
              )
            );

          updateCamera(
            state
          );
        },
        {
          passive:
            false,
        }
      );
    }

    // -------------------------------------------------------------
    // Eye-Dome Lighting configuration
    // -------------------------------------------------------------

    const EDL_STRENGTH = 18.0;
    const EDL_RADIUS = 1.5;
    const EDL_MIN_SHADE = 0.35;

    const edlTarget =
      new THREE.WebGLRenderTarget(
        1,
        1,
        {
          minFilter: THREE.NearestFilter,
          magFilter: THREE.NearestFilter,
          format: THREE.RGBAFormat,
          type: THREE.UnsignedByteType,
          depthBuffer: true,
          stencilBuffer: false,
        }
      );

    edlTarget.depthTexture =
      new THREE.DepthTexture(
        1,
        1,
        THREE.UnsignedIntType
      );

    edlTarget.depthTexture.minFilter =
      THREE.NearestFilter;

    edlTarget.depthTexture.magFilter =
      THREE.NearestFilter;

    const edlMaterial =
      new THREE.ShaderMaterial({
        depthTest: false,
        depthWrite: false,

        uniforms: {
          tColor: {
            value: edlTarget.texture,
          },

          tDepth: {
            value: edlTarget.depthTexture,
          },

          uResolution: {
            value: new THREE.Vector2(1, 1),
          },

          uNear: {
            value: 0.001,
          },

          uFar: {
            value: 100.0,
          },

          uStrength: {
            value: EDL_STRENGTH,
          },

          uRadius: {
            value: EDL_RADIUS,
          },

          uMinShade: {
            value: EDL_MIN_SHADE,
          },

          uBackground: {
            value: new THREE.Vector3(
              36 / 255,
              40 / 255,
              46 / 255
            ),
          },
        },

        vertexShader: `
          varying vec2 vUv;

          void main() {
            vUv = uv;

            gl_Position =
              vec4(position.xy, 0.0, 1.0);
          }
        `,

        fragmentShader: `
          uniform sampler2D tColor;
          uniform sampler2D tDepth;

          uniform vec2 uResolution;
          uniform float uNear;
          uniform float uFar;
          uniform float uStrength;
          uniform float uRadius;
          uniform float uMinShade;
          uniform vec3 uBackground;

          varying vec2 vUv;

          float linearDepth(float d) {
            return (
              uNear * uFar
            ) / (
              uFar - d * (uFar - uNear)
            );
          }

          void main() {
            vec4 sourceColor =
              texture2D(tColor, vUv);

            float depth =
              texture2D(tDepth, vUv).r;

            // Empty pixels use the dark neutral background.
            if (sourceColor.a < 0.5) {
              gl_FragColor =
                vec4(uBackground, 1.0);

              return;
            }

            float centerDepth =
              log(
                max(linearDepth(depth), 0.000001)
              );

            float response = 0.0;

            for (int i = 0; i < 8; i++) {
              float angle =
                float(i) * 0.78539816339;

              vec2 direction =
                vec2(cos(angle), sin(angle));

              vec2 offset =
                direction
                * uRadius
                / uResolution;

              vec2 sampleUv =
                vUv + offset;

              if (
                sampleUv.x < 0.0 ||
                sampleUv.x > 1.0 ||
                sampleUv.y < 0.0 ||
                sampleUv.y > 1.0
              ) {
                continue;
              }

              vec4 neighborColor =
                texture2D(tColor, sampleUv);

              // Do not darken isolated flying points
              // merely because their neighbors are empty.
              if (neighborColor.a < 0.5) {
                continue;
              }

              float neighborDepth =
                texture2D(tDepth, sampleUv).r;

              float neighborLogDepth =
                log(
                  max(
                    linearDepth(neighborDepth),
                    0.000001
                  )
                );

              response += max(
                0.0,
                centerDepth - neighborLogDepth
              );
            }

            response /= 8.0;

            float shade =
              max(
                uMinShade,
                exp(-uStrength * response)
              );

            gl_FragColor =
              vec4(
                sourceColor.rgb * shade,
                1.0
              );
          }
        `,
      });

    const edlScene =
      new THREE.Scene();

    const edlCamera =
      new THREE.Camera();

    const edlQuad =
      new THREE.Mesh(
        new THREE.PlaneGeometry(2, 2),
        edlMaterial
      );

    edlQuad.frustumCulled = false;

    edlScene.add(edlQuad);

    function renderPointCloudEDL(
      sceneState,
      camera,
      rect
    ) {
      const pixelRatio =
        renderer.getPixelRatio();

      const width =
        Math.max(
          1,
          Math.round(rect.width * pixelRatio)
        );

      const height =
        Math.max(
          1,
          Math.round(rect.height * pixelRatio)
        );

      if (
        edlTarget.width !== width ||
        edlTarget.height !== height
      ) {
        edlTarget.setSize(width, height);
      }

      sceneState.material.uniforms
        .uViewportHeight.value = height;

      sceneState.material.uniforms
        .uPixelRatio.value = pixelRatio;

      camera.aspect =
        rect.width / rect.height;

      camera.updateProjectionMatrix();

      // Pass 1: render point colors and depths.
      renderer.setRenderTarget(edlTarget);

      renderer.setScissorTest(false);
      renderer.setClearColor(0x000000, 0);
      renderer.clear(true, true, true);

      renderer.render(
        sceneState.scene,
        camera
      );

      // Pass 2: apply Eye-Dome Lighting.
      renderer.setRenderTarget(null);

      edlMaterial.uniforms.uResolution.value.set(
        width,
        height
      );

      edlMaterial.uniforms.uNear.value =
        camera.near;

      edlMaterial.uniforms.uFar.value =
        camera.far;

      edlMaterial.uniforms.uRadius.value =
        EDL_RADIUS * pixelRatio;

      // Sample-specific background.
      const activeSample =
        ROWS[activeRowIndex];

      const sampleKey =
        `${activeSample.dataset}/${activeSample.sample_idx}`;

      const darkBackgroundSamples = [
        "WMGStereo-Indoor/81",
        "WMGStereo-Indoor/15",
        "iBims-1/60",
        "NYU-Depth-V2/97",
      ];

      const darkBackground =
        darkBackgroundSamples.includes(sampleKey);

      if (darkBackground) {
        edlMaterial.uniforms.uBackground.value.set(
          36 / 255,
          40 / 255,
          46 / 255
        );
      }
      else {
        edlMaterial.uniforms.uBackground.value.set(
          1.0,
          1.0,
          1.0
        );
      }

      const left =
        Math.max(0, rect.left);

      const right =
        Math.min(
          rendererWidth,
          rect.right
        );

      const top =
        Math.max(0, rect.top);

      const bottom =
        Math.min(
          rendererHeight,
          rect.bottom
        );

      // Preserve the full viewport when a cell is
      // partially outside the visible canvas.
      renderer.setViewport(
        rect.left,
        rendererHeight - rect.bottom,
        rect.width,
        rect.height
      );

      renderer.setScissor(
        left,
        rendererHeight - bottom,
        right - left,
        bottom - top
      );

      renderer.setScissorTest(true);

      renderer.render(
        edlScene,
        edlCamera
      );
    }

    let rendererWidth = 0;
    let rendererHeight = 0;
    let rendererTop = -1;

    function resizeRenderer() {
      const width =
        Math.max(
          1,
          document.documentElement.clientWidth
        );

      let visibleTop = 0;
      let visibleBottom =
        window.innerHeight;

      if (
        window.parent !== window &&
        window.frameElement
      ) {
        const frameRect =
          window.frameElement.getBoundingClientRect();

        const parentHeight =
          window.parent.innerHeight;

        visibleTop =
          Math.max(
            0,
            -frameRect.top
          );

        visibleBottom =
          Math.min(
            window.innerHeight,
            parentHeight - frameRect.top
          );
      }

      const top =
        Math.max(
          0,
          Math.min(
            Math.max(0, window.innerHeight - 1),
            Math.floor(visibleTop)
          )
        );

      const height =
        Math.max(
          1,
          Math.ceil(visibleBottom) - top
        );

      const canvasTop =
        top + window.scrollY;

      if (rendererTop !== canvasTop) {
        rendererTop = canvasTop;

        canvas.style.top =
          `${canvasTop}px`;

        renderDirty = true;
      }

      if (
        rendererWidth !== width ||
        rendererHeight !== height
      ) {
        rendererWidth = width;
        rendererHeight = height;

        canvas.style.width =
          `${width}px`;

        canvas.style.height =
          `${height}px`;

        renderer.setSize(
          width,
          height,
          false
        );

        renderDirty = true;
      }
    }

    function render() {
      resizeRenderer();

      if (renderDirty) {
        renderDirty = false;

        renderer.setRenderTarget(null);
        renderer.setScissorTest(false);
        renderer.setClearColor(0x000000, 0);
        renderer.clear(true, true, true);

        // Only render the currently selected sample.
        const state =
          rowStates.get(activeRowIndex);

        if (
          state &&
          !state.loading &&
          state.scenes
        ) {
          for (
            const [
              methodKey,
              sceneState,
            ]
            of state.scenes
          ) {
            const cell =
              cellMap.get(
                `${activeRowIndex}:${methodKey}`
              );

            if (!cell) {
              continue;
            }

            const cellRect =
              cell.getBoundingClientRect();

            const canvasRect =
              canvas.getBoundingClientRect();

            const rect =
              new DOMRect(
                cellRect.left - canvasRect.left,
                cellRect.top - canvasRect.top,
                cellRect.width,
                cellRect.height
              );

            if (
              rect.width <= 0 ||
              rect.height <= 0 ||
              rect.bottom <= 0 ||
              rect.top >= rendererHeight ||
              rect.right <= 0 ||
              rect.left >= rendererWidth
            ) {
              continue;
            }

            renderPointCloudEDL(
              sceneState,
              state.camera,
              rect
            );
          }
        }

        renderer.setRenderTarget(null);
        renderer.setScissorTest(false);
      }

      requestAnimationFrame(render);
    }

    window.addEventListener(
      "resize",
      () => {
        renderDirty = true;
      }
    );

    window.addEventListener(
      "scroll",
      () => {
        renderDirty = true;
      },
      { passive: true }
    );

    makeGrid();

    const layoutObserver =
      new ResizeObserver(
        () => {
          renderDirty = true;
        }
      );

    layoutObserver.observe(grid);
    layoutObserver.observe(
      document.getElementById("page")
    );

    requestAnimationFrame(render);
  </script>
</body>
</html>
"""

    html = html.replace(
        "VAR_METHOD_COUNT",
        str(1 + len(METHODS)),
    )

    html = html.replace(
        "VAR_METHODS",
        methods_json,
    )

    html = html.replace(
        "VAR_ROWS",
        rows_json,
    )

    return html


def main():
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows_meta = []

    for row_idx, (
        dataset_name,
        sample_idx,
    ) in enumerate(SAMPLES):

        row = build_row(
            dataset_name=dataset_name,
            sample_idx=sample_idx,
            row_idx=row_idx,
        )

        row_filename = (
            f"row_{row_idx:03d}.bin.gz"
        )

        row_path = (
            DATA_DIR
            / row_filename
        )

        write_binary_row(
            row_path,
            row,
        )

        rows_meta.append(
            {
                "dataset": dataset_name,
                "sample_idx": sample_idx,
                "input_file": row["input_file"],
                "file": (
                    PUBLIC_DATA_ROOT
                    + "/"
                    + row_filename
                ),
            }
        )

    HTML_PATH.write_text(
        make_html(
            rows_meta
        ),
        encoding="utf-8",
    )

    print()
    print(
        f"Wrote: {HTML_PATH}"
    )

    print(
        f"Rows:  {len(rows_meta)}"
    )

    print()
    print(
        "Preview with:"
    )

    print(
        "python -m http.server "
        "8000 "
        "-d out/figures/interactive_pcd_grid"
    )

    print()
    print(
        "Then open:"
    )

    print(
        "http://127.0.0.1:8000/"
    )


if __name__ == "__main__":
    main()
