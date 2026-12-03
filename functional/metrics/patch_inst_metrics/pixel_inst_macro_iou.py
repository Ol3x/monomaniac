import torch
import torch.nn.functional as F

def pixel_inst_macro_iou(
            pred_pixel_inst_logits : torch.Tensor, 
            targ_pixel_inst        : torch.Tensor,
):
        """
        args :
            pred_pixel_inst_logits : (B,K,Hn,Wn)
            targ_pixel_inst        : (B,Hn,Wn) in [-1, 0, ..., K - 1]
            where -1 means invalid (no target for supervision)
        returns :
            (B,) macro IoU for each sample, computed as the 
        equal-weight average of IoUs over classes present in the target.
        core assumption : at least one valid pixel per sample
        """
        K = pred_pixel_inst_logits.shape[1]

        valid_mask = targ_pixel_inst > -1         # (B,Hn,Wn)
        target_cls = targ_pixel_inst.clamp(min=0) # (B,Hn,Wn)

        pred_inst = torch.argmax(
            pred_pixel_inst_logits,
            dim=1,
        ) # (B,Hn,Wn)

        pred_1h = F.one_hot(
            pred_inst,
            K,
        ).permute(0,3,1,2).bool() # (B,K,Hn,Wn)

        targ_1h = F.one_hot(
            target_cls,
            K,
        ).permute(0,3,1,2).bool() # (B,K,Hn,Wn)

        intersection = (pred_1h & targ_1h & valid_mask[:,None]).sum(dim=(2,3)) # (B,K)
        union        = ((pred_1h | targ_1h) & valid_mask[:,None]).sum(dim=(2,3)) # (B,K)

        iou = intersection.float() / union.clamp(min=1).float() # (B,K)

        class_present = (
            targ_1h & valid_mask[:, None]
        ).any(dim=(2,3)) # (B,K)

        iou = iou * class_present # (B,K)

        per_sample_macro = iou.sum(dim=1) / class_present.sum(dim=1) # (B,)

        return per_sample_macro


# smoke test
if __name__ == "__main__":

    B  = 4
    Hn = 768
    Wn = 1024
    K = 3

    pred_pixel_inst_logits = torch.randn(B,K,Hn,Wn)
    targ_pixel_inst = torch.randint(0, K, (B,Hn,Wn))
    invalid_mask = torch.rand(B, Hn, Wn) < 0.1
    targ_pixel_inst[invalid_mask] = -1

    metric = pixel_inst_macro_iou(pred_pixel_inst_logits, targ_pixel_inst)

    assert metric.shape == (B,)
    assert metric.isfinite().all()
    assert (metric >= 0).all()
    assert (metric <= 1).all()