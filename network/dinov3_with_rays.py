# dinov3_with_rays.py

import torch
import torch.nn as nn

from external_repos.repo_paths import DINOV3_ROOT

class DinoV3WithRays(nn.Module):
    def __init__(
            self, 
            repo_dir, 
            ckpt_path : str | None,
            variant : str,
    ):
        super().__init__()
        self.img_channels = 3
        self.ray_channels = 3

        valid_variants = [
            "dinov3_vits16",
            "dinov3_vits16plus",
            "dinov3_vitb16",
            "dinov3_vitl16",
            "dinov3_vitl16plus",
            "dinov3_vith16plus",
            "dinov3_vit7b16",
        ]

        assert variant in valid_variants

        self.net = torch.hub.load(
            repo_dir,
            variant,
            source="local",
            pretrained=False,
        )

        self.embed_dim = self.net.embed_dim
        self.patch_size = self.net.patch_size

        self.register_buffer(
            "rgb_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        if ckpt_path is not None:

            ckpt = torch.load(ckpt_path, map_location="cpu")
            state_dict = ckpt.get("model", ckpt)

            msg = self.net.load_state_dict(state_dict, strict=False)
            assert len(msg.missing_keys) == 0, msg.missing_keys[:30]
            assert len(msg.unexpected_keys) == 0, msg.unexpected_keys[:30]

        # Modify patch embedding: 3 RGB channels -> 3 + ray_channels
        old_proj = self.net.patch_embed.proj

        assert old_proj.in_channels == 3

        new_proj = nn.Conv2d(
            in_channels=self.img_channels + self.ray_channels,
            out_channels=old_proj.out_channels,
            kernel_size=old_proj.kernel_size,
            stride=old_proj.stride,
            padding=old_proj.padding,
            bias=old_proj.bias is not None,
        )


        if ckpt_path is not None:
            with torch.no_grad():
                # Preserve pretrained RGB initialization
                new_proj.weight[:, :3] = old_proj.weight
                new_proj.weight[:, 3:] = 0

                if old_proj.bias is not None:
                    new_proj.bias.copy_(old_proj.bias)

        self.net.patch_embed.proj = new_proj

    def prepare_input(self, img, rays):
        # img: (B, 3, H, W), RGB in [0, 1]
        # rays: (B, 3, H, W), unchanged
        img = (img - self.rgb_mean) / self.rgb_std
        return torch.cat([img, rays], dim=1)

    def forward(self, img, rays):
        x = self.prepare_input(img, rays)
        return self.net.forward_features(x)["x_norm_patchtokens"]

    def forward_intermediate(self, img, rays, layers):
        x = self.prepare_input(img, rays)
        return self.net.get_intermediate_layers(
            x,
            n=layers,
            reshape=False,
        )

if __name__ == "__main__":

    repo_dir = str(DINOV3_ROOT)
    ckpt_path = "checkpoints/dinov3_vith16plus.pth"
    variant = "dinov3_vith16plus"
    device = "cuda:0"

    B,Hn,Wn = 2,768,1024
    P=16
    img = torch.randn(B, 3, Hn, Wn, device=device)
    rays = torch.randn(B, 3, Hn, Wn, device=device)

    net = DinoV3WithRays(
        repo_dir,
        ckpt_path,
        variant,
    ).to(device)

    D = net.embed_dim
    P = net.patch_size

    Hp,Wp = Hn//P, Wn//P
    Np = Hp*Wp

    with torch.inference_mode():
        y = net(img, rays)

    assert y.shape == (B, Np, D)