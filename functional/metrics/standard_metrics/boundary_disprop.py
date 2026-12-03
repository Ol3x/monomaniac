# boundary_disprop.py

import torch
import numpy as np
from numpy.typing import NDArray

from functional.scale_shift_invariance import (
    optimal_scale_pcd_masked,
    optimal_scale_shift_pcd_masked,
)

def get_boundaries_disprop(
    point_map: NDArray,
    valid: NDArray,
    return_bool: bool = False,
):

    H,W = point_map.shape[:2]

    valid = valid.astype(bool)

    horiz_valid = valid[:, :-1] & valid[:, 1:]
    verti_valid = valid[:-1, :] & valid[1:, :]

    grid_i, grid_j = np.meshgrid(
        np.arange(H, dtype=np.int64),
        np.arange(W, dtype=np.int64),
        indexing="ij",
    )
    verts = np.stack([grid_i, grid_j], axis=-1)  # (H,W,2)

    right = verts[  :, 1:]  # (H,W-1,2)
    bot   = verts[ 1:,  :]  # (H-1,W,2)
    left  = verts[  :,:-1]  # (H,W-1,2)
    top   = verts[:-1,  :]  # (H-1,W,2)

    horiz = np.stack([left,right], axis=2) # (H,W-1,2,2)
    verti = np.stack([ top,  bot], axis=2) # (H-1,W,2,2)

    padded_horiz = np.pad(
        horiz, 
        pad_width=((0,0),(1,1),(0,0),(0,0)), 
        mode="edge", # borders and corners replication 
    ) # (H,W+1,2,2)

    padded_verti = np.pad(
        verti, 
        pad_width=((1,1),(0,0),(0,0),(0,0)), 
        mode="edge", # borders and corners replication 
    ) # (H+1,W,2,2)

    horiz_left  = padded_horiz[  :,:-2] # (H,W-1,2,2) 
    horiz_right = padded_horiz[  :, 2:] # (H,W-1,2,2)

    verti_top   = padded_verti[:-2,  :] # (H-1,W,2,2)  
    verti_bot   = padded_verti[ 2:,  :] # (H-1,W,2,2)

    horiz_pts       = point_map[horiz      [...,0],       horiz[...,1]] # (H,W-1,2,3)
    horiz_left_pts  = point_map[horiz_left [...,0],  horiz_left[...,1]] # (H,W-1,2,3)
    horiz_right_pts = point_map[horiz_right[...,0], horiz_right[...,1]] # (H,W-1,2,3)

    verti_pts       = point_map[verti      [...,0],       verti[...,1]] # (H-1,W,2,3)
    verti_top_pts   = point_map[verti_top  [...,0],   verti_top[...,1]] # (H-1,W,2,3)
    verti_bot_pts   = point_map[verti_bot  [...,0],   verti_bot[...,1]] # (H-1,W,2,3)

    horiz_vect       =       horiz_pts[:,:,1] -       horiz_pts[:,:,0]  # (H,W-1,3)
    horiz_left_vect  =  horiz_left_pts[:,:,1] -  horiz_left_pts[:,:,0]  # (H,W-1,3)
    horiz_right_vect = horiz_right_pts[:,:,1] - horiz_right_pts[:,:,0]  # (H,W-1,3)

    verti_vect       =       verti_pts[:,:,1] -       verti_pts[:,:,0]  # (H-1,W,3)
    verti_top_vect   =   verti_top_pts[:,:,1] -   verti_top_pts[:,:,0]  # (H-1,W,3)
    verti_bot_vect   =   verti_bot_pts[:,:,1] -   verti_bot_pts[:,:,0]  # (H-1,W,3)

    horiz_size       = np.linalg.norm(horiz_vect,       axis=-1) # (H,W-1)
    horiz_left_size  = np.linalg.norm(horiz_left_vect,  axis=-1) # (H,W-1)
    horiz_right_size = np.linalg.norm(horiz_right_vect, axis=-1) # (H,W-1)

    verti_size     = np.linalg.norm(verti_vect,     axis=-1)     # (H-1,W)
    verti_top_size = np.linalg.norm(verti_top_vect, axis=-1)     # (H-1,W)
    verti_bot_size = np.linalg.norm(verti_bot_vect, axis=-1)     # (H-1,W)

    horiz_neighbors = np.stack(
        [
            horiz_left_size,
            horiz_right_size,
        ],
        axis=0,
    )

    verti_neighbors = np.stack(
        [
            verti_top_size,
            verti_bot_size,
        ],
        axis=0,
    )

    eps = 1e-3
    horiz_nb_pseudomin = np.min(
        np.where(horiz_neighbors > eps, horiz_neighbors, np.inf),
        axis=0,
    ) # (H,W-1)

    verti_nb_pseudomin = np.min(
        np.where(verti_neighbors > eps, verti_neighbors, np.inf),
        axis=0,
    ) # (H-1,W)

    disprop_factor = 6.0
    max_conti_size = 0.3
    horiz_disc = (
        (horiz_size >= horiz_nb_pseudomin * disprop_factor) | 
        (np.max(horiz_neighbors, axis=0) <= eps)            |
        (horiz_size > max_conti_size)
    )
    verti_disc = (
        (verti_size >= verti_nb_pseudomin * disprop_factor) | 
        (np.max(verti_neighbors, axis=0) <= eps)            |
        (verti_size > max_conti_size)
    )

    if return_bool:
        return horiz_disc, verti_disc
    else:
        edges_conti_2d = np.concatenate(
            [
                horiz[~horiz_disc & horiz_valid],
                verti[~verti_disc & verti_valid],
            ], axis=0,
        )

        edges_disc_2d = np.concatenate(
            [
                horiz[horiz_disc & horiz_valid],
                verti[verti_disc & verti_valid],
            ], axis=0,
        )

        global_2d_to_1d_idx = np.ravel_multi_index(
            (verts[...,0], verts[...,1]),
            dims=(H,W)
        )

        edges_conti = global_2d_to_1d_idx[
            edges_conti_2d[...,0], edges_conti_2d[...,1]
        ]

        edges_disc = global_2d_to_1d_idx[
            edges_disc_2d[...,0], edges_disc_2d[...,1]
        ]

        return edges_conti, edges_disc

@torch.no_grad()
def disc_IoU(
    pred_pmap: torch.Tensor,
    targ_pmap: torch.Tensor,
    valid: torch.Tensor,
    pcd_alignment: str,
):
    """
    Args:
        pred_pmap, targ_pmap : (B,H,W,3)
        valid                : (B,H,W)
        pcd_alignment        : "none", "scale", or "scale_shift"

    Returns:
        biou : (B,) discontinuity IoU, float32
    """
    B,H,W,_ = targ_pmap.shape
    scores = []

    pred_pcd = pred_pmap.reshape(B,H*W,3)
    targ_pcd = targ_pmap.reshape(B,H*W,3)
    valid_flat = valid.reshape(B,H*W)

    if pcd_alignment == "scale":
        pred_pcd = optimal_scale_pcd_masked(
            pred_pcd, targ_pcd, valid_flat,
        )
    elif pcd_alignment == "scale_shift":
        pred_pcd = optimal_scale_shift_pcd_masked(
            pred_pcd, targ_pcd, valid_flat,
        )

    for b in range(B):
        pred = pred_pcd[b].cpu().numpy().reshape(H,W,3)
        targ = targ_pcd[b].cpu().numpy().reshape(H,W,3)
        mask = valid[b].cpu().numpy().reshape(H,W).astype(bool)

        pred_hz_disc, pred_vt_disc = get_boundaries_disprop(
            pred,
            valid=mask,
            return_bool=True,
        )

        targ_hz_disc, targ_vt_disc = get_boundaries_disprop(
            targ,
            valid=mask,
            return_bool=True,
        )

        horiz_valid = mask[:, :-1] & mask[:, 1:]
        verti_valid = mask[:-1, :] & mask[1:, :]

        pred_hz_disc &= horiz_valid
        targ_hz_disc &= horiz_valid

        pred_vt_disc &= verti_valid
        targ_vt_disc &= verti_valid

        hz_inter = (pred_hz_disc & targ_hz_disc).sum()
        vt_inter = (pred_vt_disc & targ_vt_disc).sum()

        hz_union = (pred_hz_disc | targ_hz_disc).sum()
        vt_union = (pred_vt_disc | targ_vt_disc).sum()

        inter = hz_inter + vt_inter
        union = hz_union + vt_union

        scores.append(inter / union if union > 0 else np.nan)

    return torch.tensor(
        scores,
        dtype=torch.float32,
        device=pred_pmap.device,
    )


if __name__ == "__main__":

    from pathlib import Path

    import cv2
    import polyscope as ps

    sample_viz_data_dir = Path("out/viz/WMGStereo-Indoor/07")

    img = cv2.imread(
        sample_viz_data_dir / "rgb.png", 
        cv2.IMREAD_UNCHANGED,
    )[:,:,:3][:,:,::-1]

    rays    = np.load(sample_viz_data_dir /    "rays.npz")["data"]
    valid   = np.load(sample_viz_data_dir /   "valid.npz")["data"]
    pmap    = np.load(sample_viz_data_dir / "pmap_gt.npz")["data"]


    edges_conti, edges_disc = get_boundaries_disprop(
        pmap,
        valid=valid,
    )

    axis_nodes = np.array(
        [
            [0,0,0],
            [1,0,0],
            [0,1,0],
            [0,0,1],
        ]
    )

    axis_edges = np.array(
        [
            [0,1],
            [0,2],
            [0,3],
        ]
    )

    frame_z = 0.3 # meters
    rays_planar = rays / rays[:,:,2][:,:,None] * frame_z

    frame_pts = np.stack(
        [
            rays_planar[ 0, 0], # top left
            rays_planar[ 0,-1], # top right
            rays_planar[-1,-1], # bot right
            rays_planar[-1, 0], # bot left
        ],
        axis=0
    )

    cam_verts = np.concatenate(
        [
            np.array([[0,0,0]]),
            frame_pts,
        ], axis=0
    ) # origin, top left, top right, bot right, bot left

    cam_faces = np.array(
        [
            [0,1,2],
            [0,2,3],
            [0,3,4],
            [0,4,1],
        ]
    )

    ps.set_verbosity(0)
    ps.set_navigation_style("first_person")
    ps.set_up_dir("neg_y_up")
    ps.init()
    ps.set_ground_plane_mode("none")

    ps.register_point_cloud(
        name = "cam point",
        points = np.array([[0,0,0]]),
        enabled = False,
        radius = 0.0001,
        point_render_mode = "sphere",
        transparency = 1.0,
    )

    ps.register_surface_mesh(
        name = "cam frame",
        vertices = cam_verts,
        faces = cam_faces,
        enabled = True,
        color = np.array([229,174,21]) / 255.0,
        edge_width = 1.0,
        transparency=0.75,
    )

    ps.register_curve_network(
        name = "axis",
        nodes = axis_nodes,
        edges = axis_edges,
        enabled = False,
        radius = 0.00007,
    )

    ps_pmap = ps.register_point_cloud(
        name = f"points",
        points = pmap[valid],
        enabled = True,
        radius = 0.0005,
        point_render_mode = "sphere",
        transparency = 1.0,
    )
    ps_pmap.add_color_quantity(
        name="rgb",
        values=img[valid].astype(np.float32) / 255.0,
        enabled=True,
    )

    ps.register_curve_network(
        name="conti",
        nodes=pmap.reshape(-1,3),
        edges=edges_conti,
        enabled=False,
        radius=0.0001,
        color=np.array([0,1,0]),
    )

    ps.register_curve_network(
        name="disc",
        nodes=pmap.reshape(-1,3),
        edges=edges_disc,
        enabled=False,
        radius=0.0001,
        color=np.array([1,0,0]),
    )

    ps.show()

    # BIoU smoke test
    rng = np.random.default_rng(42)

    pred = pmap.copy()
    pred += rng.normal(0, 0.01, size=pred.shape)

    targ = torch.from_numpy(pmap).float().unsqueeze(0)
    pred = torch.from_numpy(pred).float().unsqueeze(0)
    mask = torch.from_numpy(valid).bool().unsqueeze(0)

    shifted = torch.roll(targ, shifts=5, dims=2)

    print("Identical:", disc_IoU(targ, targ, mask, align_pcds=False).item())
    print("Noisy:    ", disc_IoU(pred, targ, mask, align_pcds=False).item())
    print("Shifted:  ", disc_IoU(shifted, targ, mask, align_pcds=False).item())

    print("Aligned noisy:", disc_IoU(pred, targ, mask, align_pcds=True).item())