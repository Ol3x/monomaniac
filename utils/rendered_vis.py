import numpy as np
from numpy.typing import NDArray

def rendered_vis(
        rendered : NDArray,
    ):
    """
    Args:
        rendered : (H,W) np.bool with True for rendered
    Returns:
        rendered_vis : (H,W,3) with green for rendered and red for non-rendered
    """

    rendered_vis = np.empty((*rendered.shape, 3), dtype=np.uint8)
    rendered_vis[rendered] = np.array([0, 255, 0], dtype=np.uint8)   # green
    rendered_vis[~rendered] = np.array([255, 0, 0], dtype=np.uint8)  # red

    return rendered_vis