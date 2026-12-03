import torch
import torch.nn.functional as F

@torch.no_grad()
def patch_num_inst_macro_IoU(
    pred_num_inst_logits : torch.float32, 
    targ_num_inst        : torch.long, 
):
    """
    args :
        pred_num_inst_logits : (B,K,Hn//P,Wn//P) logits
        targ_num_inst : (B,Hn//P,Wn//P), 0 means 1 instance in the patch, 1 means 2 instances
        and so on.
    returns : (B,) macro IoU for each sample, computed as the 
    equal-weight average of IoUs over classes present in the target.
    Core assumption : all patch have at least one instance.
    """
    K = pred_num_inst_logits.shape[1]

    pred_num_inst = torch.argmax(
        pred_num_inst_logits,
        dim=1,
    ) # (B,Hn//P,Wn//P)

    pred_1h = F.one_hot(
        pred_num_inst,
        K,
    ).permute(0,3,1,2).bool() # (B,Ck,Hn//P,Wn//P)

    targ_1h = F.one_hot(
        targ_num_inst,
        K,
    ).permute(0,3,1,2).bool() # (B,Ck,Hn//P,Wn//P)

    intersection = (pred_1h & targ_1h).sum(dim=(2,3)) # (B,Ck)
    union        = (pred_1h | targ_1h).sum(dim=(2,3)) # (B,Ck)

    iou = intersection.float() / union.clamp(min=1).float() # (B,Ck)

    class_present = targ_1h.sum(dim=(2,3)) > 0 # (B,Ck)
    iou = iou * class_present # (B,Ck)

    per_sample_macro = iou.sum(dim=1) / class_present.sum(dim=1) # (B,)

    return per_sample_macro

# smoke test
if __name__ == "__main__":

    import torch

    B  = 4
    Hn = 768
    Wn = 1024
    K = 3
    P = 16

    pred_num_inst_logits = torch.randn(B,K,Hn//P,Wn//P)
    targ_num_inst = torch.randint(0, K, (B,Hn//P,Wn//P))

    macro_iou = patch_num_inst_macro_IoU(
        pred_num_inst_logits,
        targ_num_inst,
    )

    assert macro_iou.shape == (B,)
    assert macro_iou.isfinite().all()