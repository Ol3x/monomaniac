# depth_to_viz.py

import torch
import numpy as np
import matplotlib

def depth_to_viz(
    depth: torch.Tensor,
    valid: torch.Tensor,
):
    """
    depth, valid: (B, H, W)
    """
    depth = depth.detach().cpu().numpy()
    valid = valid.detach().cpu().numpy().astype(bool)

    cmap = matplotlib.colormaps.get_cmap('Spectral')

    d_min = np.array([
        np.percentile(d[v], 1) if v.any() else 0
        for d, v in zip(depth, valid)
    ])[:, None, None]

    d_max = np.array([
        np.percentile(d[v], 99) if v.any() else 0
        for d, v in zip(depth, valid)
    ])[:, None, None]

    vis_depth = (depth - d_min) / np.maximum(d_max - d_min, 1e-8)
    vis_depth = np.clip(vis_depth, 0, 1)
    vis_depth = np.where(valid, vis_depth, 0)

    viz = (cmap(vis_depth)[..., :3] * 255).astype(np.uint8)
    viz[~valid] = 0

    return viz