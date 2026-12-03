import torch

from functional.scale_shift_invariance import optimal_scale_flat

def patch_inst_e_depth_loss(
        pred_topk_anchor_e_depth : torch.Tensor, 
        targ_topk_anchor_e_depth : torch.Tensor, 
        targ_num_inst            : torch.Tensor,
        invert_depth    : bool,
        scale_invariant : bool,
):
    """
    args :
        pred_topk_anchor_e_depth, targ_topk_anchor_e_depth : (B,K,Hn/P,Wn/P)
        float32 strictly positive, except -1 for inactive
        Target is ordered from closest euclidean depth to 
        farthest, with with zeros for non existing instances. 
        For instance, if there is 1  instance --> (dist_1, -1, -1), 
        2 instances : (dist_1, dist_2, -1).
        targ_num_inst : (B,Hn//P,Wn//P) integer values (long dtype), corresponds 
        to the GT number of instances. 0 means 1, 1 means 2 instances, and so on.
        Assumes topk_anchor_e_depth always has zeros at invalid positions.
        Assumes all patch have at least one instance
        (which is enforced by the current process script).

    returns (B,) mean loss per patch instance for each sample
    """
    K = targ_topk_anchor_e_depth.shape[1]
    valid_mask = (
        torch.arange(
            K, 
            device=pred_topk_anchor_e_depth.device,
        )[None, :, None, None] <= targ_num_inst.unsqueeze(1)
    ) # (B,K,Hn/P,Wn/P)

    pred_topk_anchor_e_depth = pred_topk_anchor_e_depth.flatten(1) # (B, K*(Hn/P)*(Wn/P))
    targ_topk_anchor_e_depth = targ_topk_anchor_e_depth.flatten(1) # (B, K*(Hn/P)*(Wn/P))
    valid_mask = valid_mask.flatten(1)                             # (B, K*(Hn/P)*(Wn/P))

    if invert_depth:
        pred_topk_anchor_e_depth = torch.where(
            valid_mask,
            1.0 / pred_topk_anchor_e_depth,
            pred_topk_anchor_e_depth,
        )
        targ_topk_anchor_e_depth = torch.where(
            valid_mask,
            1.0 / targ_topk_anchor_e_depth,
            targ_topk_anchor_e_depth,
        )

    if scale_invariant:
        pred_topk_anchor_e_depth = torch.where(
            ~valid_mask,
            0,
            pred_topk_anchor_e_depth,
        )

        targ_topk_anchor_e_depth = torch.where(
            ~valid_mask,
            0,
            targ_topk_anchor_e_depth,
        )

        pred_topk_anchor_e_depth = optimal_scale_flat(
            pred_topk_anchor_e_depth,
            targ_topk_anchor_e_depth,
        )

    l1 = torch.abs(
        pred_topk_anchor_e_depth - targ_topk_anchor_e_depth
    ) # (B, K*(Hn/P)*(Wn/P))

    # zero-out invalid entries
    l1 = l1 * valid_mask # (B, K*(Hn/P)*(Wn/P))

    # normalize by number of valid elements
    return l1.sum(dim=(1)) / valid_mask.sum(dim=(1)) # (B,)

# smoke test
if __name__ == "__main__":

    B  = 4
    Hn = 768
    Wn = 1024
    K = 3
    P = 16
    invert_depth = False
    scale_invariant = True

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

    loss = patch_inst_e_depth_loss(
        pred_topk_anchor_e_depth, 
        targ_topk_anchor_e_depth, 
        targ_num_inst,
        invert_depth,
        scale_invariant,
    )

    assert loss.shape == (B,)
    assert loss.isfinite().all()