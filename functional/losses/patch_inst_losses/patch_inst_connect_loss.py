import torch
import torch.nn.functional as F

def patch_inst_connect_loss(
    pred_connect_logits : torch.Tensor,
    targ_connect        : torch.Tensor,
    targ_num_inst       : torch.Tensor,
):
    """
    args :
        pred_connect_logits : (B,2,K,Hc,Wc)
        targ_connect :        (B, Hc, Wc, K_source, K_destination)
    returns returns (B,) mean loss per active patch instance for each sample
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

    targ_connect = targ_connect.any(
        dim=-1
    ).permute(
        0,3,1,2,
    ).long() # (B,K,Hc,Wc)

    loss = F.cross_entropy(
        pred_connect_logits, # (B,2,K,Hc,Wc)
        targ_connect,        # (B,K,Hc,Wc)
        reduction="none",
    ) # (B,K,Hc,Wc)

    loss = loss*valid_mask

    return loss.sum(dim=(1,2,3)) / valid_mask.sum(dim=(1,2,3))
    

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

    loss = patch_inst_connect_loss(
        pred_connect_logits,
        targ_connect,
        targ_num_inst,
    )

    assert loss.shape == (B,)
    assert loss.isfinite().all()