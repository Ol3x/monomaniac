import torch

from functional.scale_shift_invariance import optimal_scale_shift_pcd

def scale_translation_invariant_neighborhood_outlier_mask(
        pmap_pred : torch.Tensor,
        pmap_targ : torch.Tensor,
        P : int,
):
    """
    STINOM metric (Scale-and-Translation-Invariant Neighborhood Outlier Mask)
    args :
        pmap_pred, pmap_targ : (B,H,W,3)
    assumes H%P==0 and W%P==0
    returns (B,) STINOM values per sample
    """
    thresh = 0.05 # meters
    B,H,W,_ = pmap_pred.shape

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

    dists = torch.cdist(
        pmap_pred,
        pmap_targ,
        p=2,
    ) # (B,Hp,Wp,P**2,P**2)

    outlier = (dists.min(dim=4).values > thresh) # (B,Hp,Wp,P**2)

    outlier = outlier.reshape(
        B,H//P,W//P,P,P,
    ).permute(
        0,1,3,2,4,
    ).reshape(
        B,H,W,
    )

    return outlier.float().mean(dim=(1,2)) # (B,)


if __name__ == "__main__":

    B = 4
    H = 768
    W = 1024
    C = 3
    P = 16
    device="cuda"

    pmap_pred = torch.randn(
        (B,H,W,C),
        dtype=torch.float32,
        device = device
    )

    pmap_targ = torch.randn(
        (B,H,W,C),
        dtype=torch.float32,
        device = device
    )

    metric = scale_translation_invariant_neighborhood_outlier_mask(
        pmap_pred,
        pmap_targ,
        P
    )

    assert metric.shape == (B,)
    assert metric.isfinite().all()
    assert (metric >= 0).all()
    assert (metric <= 1).all()

    eps = 1e-5
    assert (
        scale_translation_invariant_neighborhood_outlier_mask(
            pmap_targ,
            pmap_targ,
            P
        ) < 0 + eps
    ).all()