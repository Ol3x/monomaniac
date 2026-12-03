# scale_shift_invariance.py

import torch

def optimal_scale_flat(pred, targ):
    """
    pred, targ : (B,N)
    applies (B,) scale that minimizes || pred*scale - targ ||_2
    returns scaled pred (B,N)
    """
    scale = (pred*targ).sum(dim=-1) / (pred**2).sum(dim=-1)
    return pred * scale[:,None]

def optimal_scale_flat_masked(pred, targ, valid):
    """
    pred, targ, valid : (B,N)
    applies optimal (B,) scale minimizing
    || pred*scale - targ ||_2 for valid values
    returns scaled pred (B,N) with zeros for invalid values
    """
    pred_v = torch.where(valid, pred, 0.0)
    targ_v = torch.where(valid, targ, 0.0)

    scale = (
        (pred_v*targ_v).sum(dim=-1) /
        (pred_v**2).sum(dim=-1)
    ) # (B,)

    out = pred * scale[:,None]

    return torch.where(valid, out, 0.0)

def optimal_scale_pcd(pred, targ):
    """
    pred, targ : (B,N,C)
    applies (B,) scale that minimizes || pred*scale - targ ||_F
    returns scaled pred (B,N,C)
    """
    scale = (pred*targ).sum(dim=(-2,-1)) / (pred**2).sum(dim=(-2,-1))
    return pred * scale[:,None,None]

def optimal_scale_pcd_masked(pred, targ, valid):
    """
    pred, targ : (B,N,C)
    valid : (B,N)
    applies optimal (B,) scale minimizing
    || pred*scale - targ ||_F for valid values
    returns scaled pred (B,N,C) with zeros for invalid values
    """
    pred_v = torch.where(valid[...,None], pred, 0.0)
    targ_v = torch.where(valid[...,None], targ, 0.0)

    scale = (
        (pred_v*targ_v).sum(dim=(-2,-1)) /
        (pred_v**2).sum(dim=(-2,-1))
    ) # (B,)

    out = pred * scale[:,None,None]

    return torch.where(valid[...,None], out, 0.0)

def optimal_shift_flat(pred, targ):
    """
    pred, targ : (B,N)
    applies (B,) shift that minimizes || (pred + shift) - targ ||_2 
    returns translated pred (B,N)
    """
    shift = targ.mean(dim=-1) - pred.mean(dim=-1) 
    return pred + shift[:,None]

def optimal_shift_pcd(pred, targ):
    """
    pred, targ : (B,N,C)
    applies (B,C) shift that minimizes || (pred + shift) - targ ||_F 
    returns translated pred (B,N,C)
    """
    shift = targ.mean(dim=1) - pred.mean(dim=1) 
    return pred + shift[:,None,:]

def optimal_scale_shift_flat(pred, targ):
    """
    pred, targ : (B,N)
    applies optimal (B,) scale and (B,) shift minimizing
    || pred*scale + shift - targ ||_2
    returns transformed pred (B,N)
    """
    pred_mean = pred.mean(dim=-1) # (B,)
    targ_mean = targ.mean(dim=-1) # (B,)

    pred_centered = pred - pred_mean[:,None] # (B,N)
    targ_centered = targ - targ_mean[:,None] # (B,N)

    scale = (
        (pred_centered*targ_centered).sum(dim=-1) / 
        (pred_centered**2).sum(dim=-1)
    ) # (B,)

    shift = targ_mean - scale*pred_mean # (B)

    return scale[:,None]*pred + shift[:,None]

def optimal_scale_shift_flat_masked(pred, targ, valid):
    """
    pred, targ, valid : (B,N)
    applies optimal (B,) scale and (B,) shift minimizing
    || pred*scale + shift - targ ||_2
    returns transformed pred (B,N) with zeros for invalid values
    """
    pred_v = torch.where(valid, pred, 0.0)
    targ_v = torch.where(valid, targ, 0.0)

    valid_f = valid.float()
    count   = valid_f.sum(dim=-1) # (B,)

    pred_mean = pred_v.sum(dim=-1) / count # (B,)
    targ_mean = targ_v.sum(dim=-1) / count # (B,)

    pred_centered = pred_v - pred_mean[:,None] # (B,N)
    targ_centered = targ_v - targ_mean[:,None] # (B,N)

    scale = (
        (pred_centered*targ_centered*valid_f).sum(dim=-1) / 
        ((pred_centered**2)*valid_f).sum(dim=-1)
    ) # (B,)

    shift = targ_mean - scale*pred_mean # (B)

    out = scale[:,None]*pred + shift[:,None]

    return out

def optimal_scale_shift_pcd(pred, targ):
    """
    pred, targ : (B,N,C)
    applies optimal (B,) scale and (B,C) shift minimizing
    || pred*scale + shift - targ ||_F
    returns transformed pcd (B,N,C)
    """
    pred_mean = pred.mean(dim=1) # (B,C)
    targ_mean = targ.mean(dim=1) # (B,C)

    pred_centered = pred - pred_mean[:,None,:] # (B,N,C)
    targ_centered = targ - targ_mean[:,None,:] # (B,N,C)

    scale = (
        (pred_centered*targ_centered).sum(dim=(-2,-1)) / 
        (pred_centered**2).sum(dim=(-2,-1))
    ) # (B,)

    shift = targ_mean - scale[:,None]*pred_mean # (B,C)

    return scale[:,None,None]*pred + shift[:,None,:]

def optimal_scale_shift_pcd_masked(pred, targ, valid):
    """
    pred, targ : (B,N,C)
    valid : (B,N)
    applies optimal (B,) scale and (B,C) shift minimizing
    || pred*scale + shift - targ ||_F for valid values
    returns transformed pcd (B,N,C)
    """

    pred_v = torch.where(valid[...,None], pred, 0.0)
    targ_v = torch.where(valid[...,None], targ, 0.0)

    valid_f = valid.float()
    count = valid_f.sum(dim=-1) # (B,)

    pred_mean = pred_v.sum(dim=1) / count[:,None] # (B,C)
    targ_mean = targ_v.sum(dim=1) / count[:,None] # (B,C)

    pred_centered = pred_v - pred_mean[:,None,:] # (B,N,C)
    targ_centered = targ_v - targ_mean[:,None,:] # (B,N,C)

    scale = (
        (pred_centered*targ_centered*valid_f[...,None]).sum(dim=(-2,-1)) / 
        ((pred_centered**2)*valid_f[...,None]).sum(dim=(-2,-1))
    ) # (B,)

    shift = targ_mean - scale[:,None]*pred_mean # (B,C)

    out = scale[:,None,None]*pred + shift[:,None,:]

    return out

def align_relative_z_depth_and_project_on_rays(
    pmap_pred,
    pmap_targ,
    rays,
    valid,
):
    """
    pmap_pred, pmap_targ : (B,H,W,3)
    rays  : (B,H,W,3)
    valid : (B,H,W)
    """
    B,H,W = valid.shape
    pred_z_depth_rel = pmap_pred[...,2].flatten(-2) # (B,HW)
    targ_z_depth     = pmap_targ[...,2].flatten(-2) # (B,HW)
    valid_flat       = valid.flatten(-2)            # (B,HW)

    pred_z_depth_metric = optimal_scale_shift_flat_masked(
        pred_z_depth_rel, targ_z_depth, valid_flat
    ).reshape(B,H,W)

    rays_planar = rays / rays[...,2][...,None] # (B,H,W,3)

    pred_pmap = rays_planar * pred_z_depth_metric[...,None]

    return pred_pmap # (B,H,W,3)
    
# smoke test
if __name__ == "__main__":

    import torch

    B = 8
    N = 32
    C = 3

    # ---------- flat: scale ----------

    scale = 2.5
    pred_flat = torch.randn(B, N)
    targ_flat = scale * pred_flat

    pred_flat_scaled = optimal_scale_flat(pred_flat, targ_flat)

    assert torch.max(torch.abs(pred_flat_scaled - targ_flat)) < 1e-5

    # ---------- flat: masked scale ----------

    scale = 2.5
    pred_flat = torch.randn(B, N)
    targ_flat = scale * pred_flat

    valid = torch.rand(B, N) > 0.3

    targ_flat[~valid] = torch.nan

    pred_flat_scaled = optimal_scale_flat_masked(
        pred_flat, targ_flat, valid
    )

    assert torch.max(
        torch.abs(pred_flat_scaled[valid] - targ_flat[valid])
    ) < 1e-5

    assert torch.all(pred_flat_scaled[~valid] == 0)

    # ---------- flat: shift ----------

    shift = torch.randn(B)
    pred_flat = torch.randn(B, N)
    targ_flat = pred_flat + shift[:, None]

    pred_flat_trans = optimal_shift_flat(pred_flat, targ_flat)

    assert torch.max(torch.abs(pred_flat_trans - targ_flat)) < 1e-5

    # ---------- flat: affinity ----------

    scale = 2.5
    shift = torch.randn(B)
    pred_flat = torch.randn(B, N)
    targ_flat = scale * pred_flat + shift[:, None]

    pred_flat_affine = optimal_scale_shift_flat(pred_flat, targ_flat)

    assert torch.max(torch.abs(pred_flat_affine - targ_flat)) < 1e-5

    # ---------- pcd: scale ----------

    scale = 2.5
    pred_pcd = torch.randn(B, N, C)
    targ_pcd = scale * pred_pcd

    pred_pcd_scaled = optimal_scale_pcd(pred_pcd, targ_pcd)

    assert torch.max(torch.abs(pred_pcd_scaled - targ_pcd)) < 1e-5

    # ---------- pcd: masked scale ----------

    scale = 2.5
    pred_pcd = torch.randn(B, N, C)
    targ_pcd = scale * pred_pcd

    valid = torch.rand(B, N) > 0.3

    targ_pcd[~valid] = torch.nan

    pred_pcd_scaled = optimal_scale_pcd_masked(
        pred_pcd, targ_pcd, valid
    )

    assert torch.max(
        torch.abs(pred_pcd_scaled[valid] - targ_pcd[valid])
    ) < 1e-5

    assert torch.all(pred_pcd_scaled[~valid] == 0)

    # ---------- pcd: shift ----------

    shift = torch.randn(B, C)
    pred_pcd = torch.randn(B, N, C)
    targ_pcd = pred_pcd + shift[:, None, :]

    pred_pcd_trans = optimal_shift_pcd(pred_pcd, targ_pcd)

    assert torch.max(torch.abs(pred_pcd_trans - targ_pcd)) < 1e-5

    # ---------- pcd: affinity ----------

    scale = 2.5
    shift = torch.randn(B, C)
    pred_pcd = torch.randn(B, N, C)
    targ_pcd = scale * pred_pcd + shift[:, None, :]

    pred_pcd_affine = optimal_scale_shift_pcd(pred_pcd, targ_pcd)

    assert torch.max(torch.abs(pred_pcd_affine - targ_pcd)) < 1e-5


    # -------- pcd: affinity masked ------------

    # ---------- pcd: masked affinity ----------

    scale = 2.5
    shift = torch.randn(B, C)
    
    pred_pcd = torch.randn(B, N, C)
    targ_pcd = scale * pred_pcd + shift[:, None, :]

    valid = torch.rand(B, N) > 0.3

    targ_pcd[~valid] = torch.nan

    pred_pcd_affine = optimal_scale_shift_pcd_masked(
        pred_pcd, targ_pcd, valid
    )

    assert torch.max(
        torch.abs(pred_pcd_affine[valid] - targ_pcd[valid])
    ) < 1e-5

    assert torch.all(pred_pcd_affine[~valid] == 0)

    # ---------- relative z-depth alignment + ray projection ----------

    H = 8
    W = 16

    scale = 2.5
    shift = torch.randn(B)

    pred_z_depth_rel = torch.rand(B, H, W) + 0.5
    targ_z_depth = (
        scale * pred_z_depth_rel
        + shift[:, None, None]
    )

    rays = torch.randn(B, H, W, 3)
    rays[..., 2] = torch.rand(B, H, W) + 0.5

    rays_planar = rays / rays[..., 2, None]

    pmap_pred = rays_planar * pred_z_depth_rel[..., None]
    pmap_targ = rays_planar * targ_z_depth[..., None]

    valid = torch.rand(B, H, W) > 0.3

    pmap_targ[~valid] = torch.nan

    pred_pmap_aligned = align_relative_z_depth_and_project_on_rays(
        pmap_pred=pmap_pred,
        pmap_targ=pmap_targ,
        rays=rays,
        valid=valid,
    )

    assert torch.max(
        torch.abs(
            pred_pmap_aligned[valid]
            - pmap_targ[valid]
        )
    ) < 1e-5

    assert torch.all(
        pred_pmap_aligned[~valid] == 0
    )