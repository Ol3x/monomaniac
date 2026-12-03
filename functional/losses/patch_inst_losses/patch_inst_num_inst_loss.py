import torch
import torch.nn.functional as F

def patch_inst_num_inst_loss(
        pred_num_inst_logits : torch.Tensor, 
        targ_num_inst        : torch.Tensor,
):
    """
    args :
        pred_num_inst_logits : (B,K,Hn//P,Wn//P) logits
        targ_num_inst : (B,Hn//P,Wn//P) integer values (long dtype), 
            0 means 1 instance in the patch, 1 means two, and so on.
    returns (B,) mean loss per patch for each sample
    """

    loss = F.cross_entropy(
        pred_num_inst_logits, # (B,K,Hn/P,Wn/P)
        targ_num_inst,        # (B,Hn/P,Wn/P)
        reduction='none'
    ) # (B,Hn/P,Wn/P)

    return loss.mean(dim=(1,2))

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

    loss = patch_inst_num_inst_loss(
        pred_num_inst_logits,
        targ_num_inst,
    )

    assert loss.shape == (B,)
    assert loss.isfinite().all()