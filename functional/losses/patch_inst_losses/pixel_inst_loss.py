import torch
import torch.nn.functional as F

def pixel_inst_loss(
            pred_pixel_inst_logits : torch.Tensor, 
            targ_pixel_inst        : torch.Tensor,
):
        """
        args :
            pred_pixel_inst_logits : (B,K,Hn,Wn)
            targ_pixel_inst        : (B,Hn,Wn) in [-1, 0, ..., K - 1]
            where -1 means invalid (no target for supervision)
        returns :
            (B,) average loss value for each sample
        core assumption : at least one valid pixel per sample
        """
        valid_mask = targ_pixel_inst > -1         # (B,Hn,Wn)
        target_cls = targ_pixel_inst.clamp(min=0) # (B,Hn,Wn)

        loss = F.cross_entropy(
            pred_pixel_inst_logits,
            target_cls,
            reduction='none',
        ) # (B,Hn,Wn)

        loss = loss*valid_mask # (B,Hn,Wn)
        return loss.sum(dim=(1,2)) / valid_mask.sum(dim=(1,2))


# smoke test
if __name__ == "__main__":

    import torch

    B  = 4
    Hn = 768
    Wn = 1024
    K = 3

    pred_pixel_inst_logits = torch.randn(B,K,Hn,Wn)
    targ_pixel_inst = torch.randint(0, K, (B,Hn,Wn))
    invalid_mask = torch.rand(B, Hn, Wn) < 0.1
    targ_pixel_inst[invalid_mask] = -1

    loss = pixel_inst_loss(pred_pixel_inst_logits, targ_pixel_inst)

    assert loss.shape == (B,)
    assert loss.isfinite().all()