import torch

from functional.scale_shift_invariance import optimal_scale_shift_pcd

def delta_1(pred, targ):
    """
    pred, targ : (B,N)
    returns (B,) with average delta_1 for each sample
    """
    ratios = torch.max(
        pred / targ, 
        targ / pred
    )
    hits = (ratios < 1.25).float()

    return hits.mean(dim=-1)

def delta_1_masked(pred, targ, valid):
    """
    pred, targ, valid : (B,N)
    returns (B,) with average delta_1 over valid cells for each sample 
    """
    ratios = torch.max(
        pred / targ, 
        targ / pred
    )
    hits = (ratios < 1.25).float()

    valid = valid.float()

    hits = hits * valid # works because (nan < 1.25) == False which zeroes out invalid

    return hits.sum(dim=-1) / valid.sum(dim=-1)

def abs_rel(pred, targ):
    """
    pred, targ : (B,N)
    returns (B,) with average absRel for each sample
    """
    ar = torch.abs((pred - targ) / (targ))

    return ar.mean(dim=-1)

def abs_rel_masked(pred, targ, valid):
    """
    pred, targ, valid : (B,N)
    returns (B,) with average absRel over valid cells for each sample 
    """
    ar = torch.abs((pred - targ) / targ)
    ar = torch.where(valid, ar, 0.0)

    return ar.sum(dim=-1) / valid.sum(dim=-1)

def patched_chamfer_l2(pmap_pred, pmap_targ):
    """
    pmap_pred, pmap_targ : (B,H,W,3), assumes H and W divisible by 16
    returns (B,) with average patch chamfer l2 distance for each sample
    """
    P = 16
    B,H,W,_ = pmap_targ.shape

    pmap_pred = pmap_pred.reshape(
        B,H//P,P,W//P,P,3,
    ).permute(
        0,1,3,5,2,4,
    ).flatten(4).permute(
        0,1,2,4,3,
    ).reshape(B*H//P * W//P, P**2, 3)

    pmap_targ = pmap_targ.reshape(
        B,H//P,P,W//P,P,3,
    ).permute(
        0,1,3,5,2,4,
    ).flatten(4).permute(
        0,1,2,4,3,
    ).reshape(B*H//P * W//P, P**2, 3)

    pmap_pred = optimal_scale_shift_pcd(pmap_pred, pmap_targ)

    pmap_targ = pmap_targ.reshape(
        B,H//P,W//P,P**2,3,
    )

    pmap_pred = pmap_pred.reshape(
        B,H//P,W//P,P**2,3,
    )

    C = torch.cdist(pmap_pred, pmap_targ, p=2)

    return 0.5 * (
        C.min(dim=3).values +
        C.min(dim=4).values
    ).mean(dim=(1,2,3))

# smoke test
if __name__ == "__main__":

    B = 8
    N = 720*1280

    pred = torch.rand((B,N)) + 1e-3
    targ = torch.rand((B,N)) + 1e-3

    # delta_1

    error = delta_1(pred, targ)

    assert torch.isfinite(error).all()
    assert error.shape == (B,)
    assert (delta_1(pred,pred) > 0.9999).all()


    # abs rel

    error = abs_rel(pred, targ)

    assert torch.isfinite(error).all()
    assert error.shape == (B,)
    assert (abs_rel(pred,pred) < 1e-5).all()

    # chamfer

    device="cuda:0"
    H = 720
    W = 1280

    pmap_pred = torch.randn((B,H,W,3)).to(device)
    pmap_targ = torch.randn((B,H,W,3)).to(device)

    error = patched_chamfer_l2(pmap_pred, pmap_targ)

    assert torch.isfinite(error).all()
    assert error.shape == (B,)
    assert (patched_chamfer_l2(pmap_pred, pmap_pred) < 1e-4).all()


    # delta_1 & absRel masked

    valid = torch.rand((B, N)) > 0.5

    pred_masked = pred.clone()
    targ_masked = targ.clone()

    pred_masked[~valid] = torch.nan
    targ_masked[~valid] = torch.nan

    error = delta_1_masked(pred_masked, targ_masked, valid)

    assert torch.isfinite(error).all()
    assert error.shape == (B,)
    assert (delta_1_masked(pred_masked, pred_masked, valid) > 0.9999).all()

    error = abs_rel_masked(pred_masked, targ_masked, valid)

    assert torch.isfinite(error).all()
    assert error.shape == (B,)
    assert (abs_rel_masked(pred_masked, pred_masked, valid) < 1e-5).all()