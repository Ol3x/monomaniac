# standardize_asserts.py
import numpy as np
from numpy.typing import NDArray

from data_processing.config import MAX_E_DEPTH

def standardize_asserts(
    img: NDArray[np.float32],
    e_depth: NDArray[np.float32],
    ray_dir: NDArray[np.float32],
    rendered: NDArray[np.bool_],
):
    """
    Args:
        img      : (H,W,3) RGB in [0,1]
        e_depth     : (H,W)
        ray_dir  : (H,W,3) unit norm rays
        rendered : (H,W) boolean
    """
    assert rendered.all(), (
        "this sample contains non-rendered data, which is a criterion for exclusion"
    )

    assert img.ndim == 3 and img.shape[-1] == 3, f"wrong img shape: {img.shape}"
    assert e_depth.ndim == 2, f"wrong e_depth shape: {e_depth.shape}"
    assert ray_dir.ndim == 3 and ray_dir.shape[-1] == 3, f"wrong ray_dir shape: {ray_dir.shape}"
    assert rendered.ndim == 2, f"wrong rendered shape: {rendered.shape}"

    H, W, _ = img.shape
    assert e_depth.shape == (H, W), f"e_depth shape {e_depth.shape} does not match img {(H, W)}"
    assert ray_dir.shape == (H, W, 3), f"ray_dir shape {ray_dir.shape} does not match img {(H, W, 3)}"
    assert rendered.shape == (H, W), f"rendered shape {rendered.shape} does not match img {(H, W)}"

    assert np.isfinite(img).all(), "img contains non-finite data after standardization"
    assert np.isfinite(e_depth).all(), "e_depth contains non-finite data after standardization"
    assert np.isfinite(ray_dir).all(), "ray_dir contains non-finite data after standardization"

    assert ((0.0 <= img) & (img <= 1.0)).all(), "img contains data outside [0,1]"

    assert (e_depth != 0).all(), "e_depth contains zero-valued data"
    assert (e_depth >= 0).all(), "e_depth contains negative data"
    assert (e_depth < MAX_E_DEPTH).all(), f"e_depth contains data that exceeds the maximum e_depth of {MAX_E_DEPTH}"

    ray_norm = np.linalg.norm(ray_dir, axis=-1)
    assert np.all(np.abs(ray_norm - 1.0) < 1e-6), "ray_dir contains non-unit-norm data"

    assert rendered.dtype == np.bool_,   f"rendered has dtype {rendered.dtype}, expected bool"
    assert img.dtype      == np.float32, f"img has dtype           {img.dtype}, expected np.float32"
    assert ray_dir.dtype  == np.float32, f"ray_dir has dtype   {ray_dir.dtype}, expected np.float32"
    assert e_depth.dtype     == np.float32, f"e_depth has dtype         {e_depth.dtype}, expected np.float32"