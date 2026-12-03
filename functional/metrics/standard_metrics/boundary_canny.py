# boundary_canny.py

import cv2
import torch
import numpy as np
from scipy.spatial import cKDTree

@torch.no_grad()
def boundary_masked_chamfer_with_valid_mask_pmap(
        pred_pmap     : torch.Tensor,
        targ_pmap     : torch.Tensor,
        valid         : torch.Tensor,
        distance      : str,
        thickness     : int,
):
    """
    Args:
        pred_pmap, targ_pmap : (B,H,W,3)
        valid : (B,H,W)
        distance : "l1" or "l2"
        thickness : boundary dilation radius in pixels

    Returns:
        chamfer : (B,) symmetric valid mean 3D boundary distance
        p2t     : (B,) valid mean predicted-to-target boundary distance
        t2p     : (B,) valid mean target-to-predicted boundary distance
    """

    p_norm = {
        "l1": 1,
        "l2": 2,
    }[distance]

    B,H,W,_ = targ_pmap.shape
    chamfers = []
    p2ts = []
    t2ps = []

    pred_pcd = pred_pmap.reshape(B,H*W,3)
    targ_pcd = targ_pmap.reshape(B,H*W,3)

    for b in range(B):
        pred  = pred_pcd[b].cpu().numpy().reshape(H,W,3)
        targ  = targ_pcd[b].cpu().numpy().reshape(H,W,3)
        valid_b = valid[b].cpu().numpy().reshape(H,W)

        z = targ[..., 2]
        z_clamp = np.clip(z, 0.1, 65)
        z_min, z_max = z_clamp[valid_b].min(), z_clamp[valid_b].max()
        z_v = np.where(valid_b, z_clamp, 0.0)
        depth_uint8 = np.clip(
            (z_v - z_min) / (z_max - z_min + 1e-5) * 255,
            0, 255
        ).astype(np.uint8) 

        boundary = cv2.Canny(depth_uint8, 100, 200) > 0

        if thickness > 0:
            kernel_size = 2 * thickness + 1

            boundary = cv2.dilate(
                boundary.astype(np.uint8),
                np.ones(
                    (kernel_size, kernel_size),
                    np.uint8,
                ),
            ).astype(bool)

        valid_inner = cv2.erode(
            valid_b.astype(np.uint8),
            np.ones((3, 3), np.uint8),
        ).astype(bool)

        p = pred[boundary & valid_inner]
        t = targ[boundary & valid_inner]

        if len(p) == 0:
            chamfers.append(float("nan"))
            p2ts.append(float("nan"))
            t2ps.append(float("nan"))
            continue

        pred_tree = cKDTree(p)
        targ_tree = cKDTree(t)

        # Predicted -> GT
        pred_to_targ = targ_tree.query(
            p,
            k=1,
            p=p_norm,
        )[0]

        # GT -> Predicted
        targ_to_pred = pred_tree.query(
            t,
            k=1,
            p=p_norm,
        )[0]

        p2t = pred_to_targ.mean()
        t2p = targ_to_pred.mean()

        chamfer = 0.5 * (
            p2t +
            t2p
        )

        chamfers.append(chamfer)
        p2ts.append(p2t)
        t2ps.append(t2p)

    return (
        torch.tensor(
            chamfers,
            dtype=torch.float32,
            device=pred_pmap.device,
        ),
        torch.tensor(
            p2ts,
            dtype=torch.float32,
            device=pred_pmap.device,
        ),
        torch.tensor(
            t2ps,
            dtype=torch.float32,
            device=pred_pmap.device,
        ),
    )

# smoke test
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    B,H,W = 2,768,1024

    targ_z_depth = torch.ones(
        (B,H,W),
        device=device,
    )

    targ_z_depth[:,:,W//2:] = 2.0

    x = torch.linspace(
        -1.0,
        1.0,
        W,
        device=device,
    ).view(1,1,W).expand(B,H,W)

    y = torch.linspace(
        -1.0,
        1.0,
        H,
        device=device,
    ).view(1,H,1).expand(B,H,W)

    targ_pmap = torch.stack(
        (
            x * targ_z_depth,
            y * targ_z_depth,
            targ_z_depth,
        ),
        dim=-1,
    )

    pred_pmap = targ_pmap.clone()
    pred_pmap[...,0] += 0.1
    pred_pmap[...,1] += 0.2
    pred_pmap[...,2] += 0.3

    valid = torch.ones(
        (B,H,W),
        dtype=torch.bool,
        device=device,
    )

    for distance in [
        "l1",
        "l2",
    ]:
        chamfer, p2t, t2p = boundary_masked_chamfer_with_valid_mask_pmap(
            pred_pmap,
            targ_pmap,
            valid,
            distance=distance,
            thickness=2,
        )

        assert chamfer.shape == (B,)
        assert p2t.shape == (B,)
        assert t2p.shape == (B,)

        assert torch.isfinite(chamfer).all()
        assert torch.isfinite(p2t).all()
        assert torch.isfinite(t2p).all()

        assert (chamfer >= 0).all()
        assert (p2t >= 0).all()
        assert (t2p >= 0).all()

        assert torch.allclose(
            chamfer,
            0.5 * (p2t + t2p),
        )

    print("Smoke test passed")