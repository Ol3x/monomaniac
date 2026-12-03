import torch.nn.functional as F

from functional.scale_shift_invariance import (
    optimal_scale_flat,
    optimal_scale_pcd,
    optimal_shift_flat,
    optimal_shift_pcd,
    optimal_scale_shift_flat,
    optimal_scale_shift_pcd,
)

def l1_batch_return(pred, targ):
    """
    pred, targ : (B,...) of identical shape
    returns (B,) mean loss for each sample
    """
    return (pred - targ).abs().flatten(1).mean(dim=1)

def l2_batch_return(pred, targ):
    """
    pred, targ : (B,...) of identical shape
    returns (B,) mean loss for each sample
    """
    return ((pred - targ)**2).flatten(1).mean(dim=1)

def metric_loss(pred, targ):
    """
    pred, targ : (B,...) of identical shape
    computes (B,) mean loss for each sample
    """
    return l1_batch_return(pred, targ)

def scale_invariant_flat_loss(pred, targ):
    """
    pred, targ : (B,N)
    returns (B,) mean loss for each sample 
    """
    return l1_batch_return(
        optimal_scale_flat(pred, targ), 
        targ,
    )

def scale_invariant_pcd_loss(pred, targ):
    """
    pred, targ : (B,N,3)
    returns (B,) mean loss for each sample
    """
    return l1_batch_return(
        optimal_scale_pcd(pred, targ), 
        targ,
    )

def shift_invariant_flat_loss(pred, targ):
    """
    pred, targ : (B,N)
    returns (B,) mean loss for each sample
    """
    return l1_batch_return(
        optimal_shift_flat(pred, targ), 
        targ,
    )

def shift_invariant_pcd_loss(pred, targ):
    """
    pred, targ : (B,N,3)
    returns (B,) mean loss for each sample
    """
    return l1_batch_return(
        optimal_shift_pcd(pred, targ), 
        targ,
    )

def scale_shift_invariant_flat_loss(pred, targ):
    """
    pred, targ : (B,N)
    returns (B,) mean loss for each sample
    """
    return l1_batch_return(
        optimal_scale_shift_flat(pred, targ), 
        targ,
    )

def scale_shift_invariant_pcd_loss(pred, targ):
    """
    pred, targ : (B,N,3)
    returns (B,) mean loss for each sample
    """
    return l1_batch_return(
        optimal_scale_shift_pcd(pred, targ), 
        targ,
    )

# smoke test
if __name__ == "__main__":

    import torch

    B = 8
    N = 32
    C = 3

    # ---------- metric loss on flat ----------

    pred = torch.randn(B, N)
    targ = pred.clone()

    loss = metric_loss(pred, targ)

    assert torch.isfinite(loss).all()
    assert loss.mean() < 1e-5
    assert loss.shape == (B,)

    # ---------- metric loss on pcd ----------

    pred = torch.randn(B, N, C)
    targ = pred.clone()

    loss = metric_loss(pred, targ)

    assert torch.isfinite(loss).all()
    assert loss.mean() < 1e-5
    assert loss.shape == (B,)

    # ---------- flat: scale invariant loss ----------

    scale = 2.5
    pred_flat = torch.randn(B, N)
    targ_flat = scale * pred_flat

    loss = scale_invariant_flat_loss(pred_flat, targ_flat)

    assert torch.isfinite(loss).all()
    assert loss.mean() < 1e-5
    assert loss.shape == (B,)


    # ---------- pcd: scale invariant loss ----------

    scale = 2.5
    pred_pcd = torch.randn(B, N, C)
    targ_pcd = scale * pred_pcd

    loss = scale_invariant_pcd_loss(pred_pcd, targ_pcd)

    assert torch.isfinite(loss).all()
    assert loss.mean() < 1e-5
    assert loss.shape == (B,)


    # ---------- flat: shift invariant loss ----------

    shift = torch.randn(B)
    pred_flat = torch.randn(B, N)
    targ_flat = pred_flat + shift[:, None]

    loss = shift_invariant_flat_loss(pred_flat, targ_flat)

    assert torch.isfinite(loss).all()
    assert loss.mean() < 1e-5
    assert loss.shape == (B,)


    # ---------- pcd: shift invariant loss ----------

    shift = torch.randn(B, C)
    pred_pcd = torch.randn(B, N, C)
    targ_pcd = pred_pcd + shift[:, None, :]

    loss = shift_invariant_pcd_loss(pred_pcd, targ_pcd)

    assert torch.isfinite(loss).all()
    assert loss.mean() < 1e-5
    assert loss.shape == (B,)


    # ---------- flat: scale-shift invariant loss ----------

    scale = 2.5
    shift = torch.randn(B)
    pred_flat = torch.randn(B, N)
    targ_flat = scale * pred_flat + shift[:, None]

    loss = scale_shift_invariant_flat_loss(pred_flat, targ_flat)

    assert torch.isfinite(loss).all()
    assert loss.mean() < 1e-5
    assert loss.shape == (B,)


    # ---------- pcd: scale-shift invariant loss ----------

    scale = 2.5
    shift = torch.randn(B, C)
    pred_pcd = torch.randn(B, N, C)
    targ_pcd = scale * pred_pcd + shift[:, None, :]

    loss = scale_shift_invariant_pcd_loss(pred_pcd, targ_pcd)

    assert torch.isfinite(loss).all()
    assert loss.mean() < 1e-5
    assert loss.shape == (B,)