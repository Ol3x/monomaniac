import torch
import torch.nn as nn

class DinoV3(nn.Module):
    def __init__(self, repo_dir, ckpt_path):
        super().__init__()
        self.net = torch.hub.load(
            repo_dir, 
            'dinov3_vitl16', 
            source='local',
            pretrained=False
        )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("model", ckpt)
        msg = self.net.load_state_dict(state_dict, strict=False)
        assert len(msg.missing_keys) == 0, msg.missing_keys[:30]
        assert len(msg.unexpected_keys) == 0, msg.unexpected_keys[:30]

    def forward(self, x):
        return self.net.forward_features(x)["x_norm_patchtokens"]
    

    def forward_intermediate(
            self, 
            x : torch.Tensor, 
            layers : tuple,
    ):
        feats = self.net.get_intermediate_layers(
            x,
            n=layers,
            reshape=False,
        )

        return feats # tuple: each [B, Np D]

if __name__ == "__main__":

    from external_repos.repo_paths import DINOV3_ROOT

    repo_dir = str(DINOV3_ROOT)
    ckpt_path = "checkpoints/dinov3_vitl16.pth"
    device = "cuda:0"
    

    net = DinoV3(repo_dir, ckpt_path)
    net = net.to(device).eval()

    B = 2
    C = 3
    Hn = 768
    Wn = 768
    D = 1024
    P = 16
    Np = (Hn*Wn)//P**2

    x = torch.randn(B, C, Hn, Wn, device=device)

    with torch.inference_mode():
        y = net(x)
    assert torch.isfinite(y).all()
    assert y.shape == (B,Np, D)

    # test forward_intermediate

    layers=(5, 11, 17, 23)

    with torch.inference_mode():
        y = net.forward_intermediate(
            x=x,
            layers=layers,
        )

    assert len(y) == len(layers)

    for i in range(len(layers)):
        assert y[i].shape == (B,Np,D)

    y[3].max()