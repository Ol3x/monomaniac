import torch

def pixel_shift_loss(
        pred_pixel_shift : torch.Tensor, 
        targ_pixel_shift : torch.Tensor, 
        targ_pixel_inst  : torch.Tensor,
):
    """
    pred_pixel_shift : (B,K,Hn,Wn)
        Per-instance shift predictions.

    targ_pixel_shift : (B,Hn,Wn)
        Target shift for each pixel.

    targ_pixel_inst : (B,Hn,Wn) in [-1, 0, ..., K-1]
        Target instance class for each pixel. -1 means invalid
        (no target for supervision).

    returns:
        (B,) mean absolute shift error over valid pixels for each sample.

    core assumptions:
        pred_pixel_shift[:, k] corresponds to instance class k.
        At least one valid pixel exists per sample.
    """
    valid_mask = targ_pixel_inst > -1          # (B,Hn,Wn)
    target_cls = targ_pixel_inst.clamp(min=0)  # (B,Hn,Wn)
    pred_pixel_shift = pred_pixel_shift.gather(
        dim=1,
        index = target_cls.unsqueeze(1),
    ).squeeze(1) # (B,Hn,Wn)

    diff = torch.abs(pred_pixel_shift - targ_pixel_shift) # (B,Hn,Wn)
    diff = diff * valid_mask                              # (B,Hn,Wn)

    return diff.sum(dim=(1,2)) / valid_mask.sum(dim=(1,2))


# smoke test
if __name__ == "__main__":

    import torch

    B  = 4
    Hn = 768
    Wn = 1024
    K = 3

    pred_pixel_shift = torch.randn((B,K,Hn,Wn))
    targ_pixel_shift = torch.randn((B,Hn,Wn))
    targ_pixel_inst = torch.randint(0, K, (B,Hn,Wn))
    invalid_mask = torch.rand(B, Hn, Wn) < 0.1
    targ_pixel_inst[invalid_mask] = -1

    loss = pixel_shift_loss(
        pred_pixel_shift,
        targ_pixel_shift,
        targ_pixel_inst,
    )

    assert loss.shape == (B,)
    assert loss.isfinite().all()