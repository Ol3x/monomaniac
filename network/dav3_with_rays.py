# dav3_with_rays.py

import os
import sys

import torch
import torch.nn as nn

from external_repos.repo_paths import DA3_ROOT


class DAV3WithRays(nn.Module):
    def __init__(
        self,
        dav3_repo_dir,
        model_dir,
    ):
        super().__init__()

        self.img_channels = 3
        self.ray_channels = 3

        dav3_repo_dir = os.path.abspath(
            dav3_repo_dir
        )

        model_dir = os.path.abspath(
            model_dir
        )

        dav3_src_dir = os.path.join(
            dav3_repo_dir,
            "src",
        )

        if dav3_src_dir not in sys.path:
            sys.path.insert(
                0,
                dav3_src_dir,
            )

        os.environ["DA3_LOG_LEVEL"] = "WARN"

        from depth_anything_3.api import DepthAnything3

        dav3 = DepthAnything3.from_pretrained(
            model_dir,
        )

        backbone = dav3.model.backbone.pretrained

        self.net = backbone

        self.embed_dim = self.net.embed_dim
        self.feature_dim = 2 * self.embed_dim
        self.patch_size = self.net.patch_size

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

        with torch.no_grad():
            new_proj.weight[:, :3] = old_proj.weight
            new_proj.weight[:, 3:] = 0

            if old_proj.bias is not None:
                new_proj.bias.copy_(
                    old_proj.bias
                )

        self.net.patch_embed.proj = new_proj

    def prepare_input(
        self,
        img,
        rays,
    ):
        return torch.cat(
            [
                img,
                rays,
            ],
            dim=1,
        )

    def forward(
        self,
        img,
        rays,
    ):
        x = self.prepare_input(
            img,
            rays,
        )

        x = x[:,None] # (B,1,6,H,W)

        outputs, _ = self.net.get_intermediate_layers(
            x,
            n=[23],
        )

        features = outputs[0][0]

        return features[:,0]

    def forward_intermediate(
        self,
        img,
        rays,
        layers,
    ):
        x = self.prepare_input(
            img,
            rays,
        )

        x = x[:,None] # (B,1,6,H,W)

        outputs, _ = self.net.get_intermediate_layers(
            x,
            n=layers,
        )

        return tuple(
            output[0][:,0]
            for output in outputs
        )


if __name__ == "__main__":

    dav3_repo_dir = str(DA3_ROOT)

    model_dir = str(
        DA3_ROOT / "checkpoints" / "DA3-LARGE-1.1"
    )

    device = "cuda:0"

    B,Hn,Wn = 2,756,1008

    img = torch.rand(
        B,
        3,
        Hn,
        Wn,
        device=device,
    )

    rays = torch.randn(
        B,
        3,
        Hn,
        Wn,
        device=device,
    )

    net = DAV3WithRays(
        dav3_repo_dir,
        model_dir,
    ).to(device)

    D = net.feature_dim
    P = net.patch_size

    Hp,Wp = Hn//P, Wn//P
    Np = Hp*Wp

    with torch.inference_mode():
        y = net(
            img,
            rays,
        )

    assert y.shape == (
        B,
        Np,
        D,
    )

    print(
        "Output shape:",
        y.shape,
    )

    print(
        "embed_dim:",
        D,
    )

    print(
        "patch_size:",
        P,
    )

    print("Smoke test passed")