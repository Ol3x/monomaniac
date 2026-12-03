import torch
import torch.nn.functional as F

def patch_inst_discontinuity_IoU(
    pred_connect_logits : torch.Tensor,
    targ_connect        : torch.Tensor,
    targ_num_inst       : torch.Tensor,
):
    """
    args :
        pred_connect_logits : (B,2,K,Hc,Wc)
        targ_connect :        (B,Hc,Wc,K_source,K_destination)
    predicts (B,) sample IoU for the negative class.
    """
    K = pred_connect_logits.shape[2]
    valid_mask = (
        torch.arange(
            K, 
            device=targ_num_inst.device,
        )[None, :, None, None] <= targ_num_inst.unsqueeze(1)
    ) # (B,K,Hp,Wp)
    Hc,Wc = targ_connect.shape[1:3]
    valid_mask = valid_mask[:,:,:Hc,:Wc]

    targ = targ_connect.any(
        dim=-1
    ).permute(
        0,3,1,2,
    ) # (B,K,Hc,Wc)

    pred = pred_connect_logits.argmax(dim=1).bool() # (B,K,Hc,Wc)

    targ = ~targ
    pred = ~pred

    intersection = (
        pred & targ & valid_mask
    ).sum(dim=(1, 2, 3))

    union = (
        (pred | targ) & valid_mask
    ).sum(dim=(1, 2, 3))

    return intersection / union.clamp_min(1)

# smoke test
if __name__ == "__main__":

    B  = 4
    Hn = 768
    Wn = 1024
    K = 3
    P = 16
    Hp = Hn//P
    Wp = Wn//P
    Hc = Hp-1
    Wc = Wp

    pred_connect_logits = torch.randn(B,2,K,Hc,Wc)
    targ_connect = torch.rand(
        B, Hc, Wc, K, K
    ) > 0.5
    targ_num_inst = torch.randint(0, K, (B,Hn//P,Wn//P))

    iou = patch_inst_discontinuity_IoU(
        pred_connect_logits,
        targ_connect,
        targ_num_inst,
    )

    assert iou.shape == (B,)
    assert iou.isfinite().all()