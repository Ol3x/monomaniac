import torch

from functional.scale_shift_invariance import optimal_scale_shift_flat_masked

def patch_inst_delta_1(
        pred_topk_anchor_e_depth : torch.float32,
        targ_topk_anchor_e_depth : torch.float32,
        targ_num_inst : torch.long,
        scale_shift_invariant : bool,
):
    """
    args :
        pred_topk_anchor_e_depth, targ_topk_anchor_e_depth : (B,K,Hn/P,Wn/P)
        positive float. Target is ordered from closest euclidean depth to 
        farthest, with with -1 for non existing instances. 
        For instance, if there is 1  instance --> (dist_1, -1, -1), 
        2 instances : (dist_1, dist_2, -1).
        targ_num_inst : (B,Hn//P,Wn//P) integer values (long dtype), corresponds 
        to the GT number of instances. 0 means 1, 1 means 2 instances, and so on.
        Assumes topk_anchor_e_depth always has -1 at invalid positions.
        Assumes all patchs have at least one instance
        (which is enforced by the current process script).

    returns (B,) delta_1 values per sample
    """
    B,K,Hp,Wp = targ_topk_anchor_e_depth.shape
    valid_mask = (
        torch.arange(
            K, 
            device=pred_topk_anchor_e_depth.device,
        )[None, :, None, None] <= targ_num_inst.unsqueeze(1)
    ) # (B,K,Hn/P,Wn/P)

    pred_topk_anchor_e_depth = pred_topk_anchor_e_depth.flatten(1) # (B, K*(Hn/P)*(Wn/P))
    targ_topk_anchor_e_depth = targ_topk_anchor_e_depth.flatten(1) # (B, K*(Hn/P)*(Wn/P))
    valid_mask = valid_mask.flatten(1)                             # (B, K*(Hn/P)*(Wn/P))

    if scale_shift_invariant:
        pred_topk_anchor_e_depth = optimal_scale_shift_flat_masked(
            pred_topk_anchor_e_depth,
            targ_topk_anchor_e_depth,
            valid_mask,
        ) # (B, K*(Hn/P)*(Wn/P))

    ratios = torch.zeros(
        (B, K*Hp*Wp),
        device = pred_topk_anchor_e_depth.device,
        dtype = torch.float32,
    ) # (B, K*(Hn/P)*(Wn/P))

    ratios[valid_mask] = torch.max(
        pred_topk_anchor_e_depth[valid_mask] / targ_topk_anchor_e_depth[valid_mask], 
        targ_topk_anchor_e_depth[valid_mask] / pred_topk_anchor_e_depth[valid_mask],
    ) 
    ratios[~valid_mask] = torch.inf
    hits = (ratios < 1.25).float() # (B, K*(Hn/P)*(Wn/P))

    return hits.sum(dim=1) / valid_mask.sum(dim=1) # (B,)

# smoke test
if __name__ == "__main__":

    B  = 4
    Hn = 768
    Wn = 1024
    K = 3
    P = 16
    scale_shift_invariant = False

    targ_topk_anchor_e_depth = torch.rand(
        B, K, Hn // P, Wn // P
    ) + 0.1
    targ_num_inst = torch.randint(0, K, (B,Hn//P,Wn//P))

    valid_mask = (
        torch.arange(K)[None, :, None, None]
        <= targ_num_inst.unsqueeze(1)
    )

    targ_topk_anchor_e_depth *= valid_mask

    pred_topk_anchor_e_depth = torch.rand(
        B, K, Hn // P, Wn // P
    ) + 0.1

    metric = patch_inst_delta_1(
        pred_topk_anchor_e_depth, 
        targ_topk_anchor_e_depth, 
        targ_num_inst,
        scale_shift_invariant,
    )

    assert metric.shape == (B,)
    assert metric.isfinite().all()

    assert (0 <= metric).all()
    assert (metric <=1).all()

    assert (
        patch_inst_delta_1(
                targ_topk_anchor_e_depth, 
                targ_topk_anchor_e_depth, 
                targ_num_inst,
                scale_shift_invariant,
        ) > 1 - 1e-4
    ).all()

    assert (
        patch_inst_delta_1(
                targ_topk_anchor_e_depth, 
                targ_topk_anchor_e_depth, 
                targ_num_inst,
                scale_shift_invariant,
        ) < 1 + 1e-4
    ).all()