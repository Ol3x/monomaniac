# moge2_network.py

import os
import sys

import torch
import torch.nn as nn

class MoGe2(nn.Module):
    def __init__(
        self,
        moge2_repo_dir,
        ckpt_path,
        resolution_level=9,
        num_tokens=None,
        use_fp16=True,
    ):
        super().__init__()

        self.moge2_repo_dir = os.path.abspath(moge2_repo_dir)

        self.ckpt_path = ckpt_path

        self.resolution_level = resolution_level
        self.num_tokens = num_tokens
        self.use_fp16 = use_fp16

        if self.moge2_repo_dir not in sys.path:
            sys.path.insert(
                0,
                self.moge2_repo_dir,
            )

        from moge.model.v2 import MoGeModel

        self.moge2 = MoGeModel.from_pretrained(
            self.ckpt_path
        ).eval()

        for p in self.moge2.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, img):
        """
        Args:
            img: (B,3,Hd,Wd), float RGB in [0,1].

        Returns:
            z_depth: (B,Hd,Wd), predicted metric z-depth.
        """
        if img.ndim != 4 or img.shape[1] != 3:
            raise ValueError(
                f"Expected img shape (B,3,Hd,Wd), "
                f"got {tuple(img.shape)}"
            )

        output = self.moge2.infer(
            img,
            num_tokens=self.num_tokens,
            resolution_level=self.resolution_level,
            force_projection=True,
            apply_mask=False,
            fov_x=None,
            use_fp16=self.use_fp16,
        )

        z_depth = output["depth"].float()

        return z_depth


# smoke test
if __name__ == "__main__":

    from external_repos.repo_paths import MOGE_ROOT

    moge2_repo_dir = str(MOGE_ROOT)
    moge2_ckpt_path = "checkpoints/moge2.pt"
    device = "cuda:0"

    net = MoGe2(
        moge2_repo_dir=moge2_repo_dir,
        ckpt_path=moge2_ckpt_path,
    )

    net = net.to(device)

    B = 4
    C = 3
    Hd = 768
    Wd = 1024

    img = torch.rand(
        B,
        C,
        Hd,
        Wd,
        device=device,
    )

    z_depth = net(img)

    assert z_depth.shape == (
        B,
        Hd,
        Wd,
    )

    assert torch.isfinite(
        z_depth
    ).all()

    B = 1

    img = torch.rand(
        B,
        C,
        Hd,
        Wd,
        device=device,
    )

    z_depth = net(img)

    assert z_depth.shape == (
        B,
        Hd,
        Wd,
    )

    assert torch.isfinite(
        z_depth
    ).all()

    print("Smoke test passed")