# dav3_network.py

import os
import sys

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


class DAV3(nn.Module):
    def __init__(
        self,
        dav3_repo_dir,
        model_dir,
        process_res=504,
    ):
        super().__init__()

        self.dav3_repo_dir = os.path.abspath(dav3_repo_dir)
        self.model_dir = os.path.abspath(model_dir)

        self.patch_size = 14
        self.process_res = process_res

        dav3_src_dir = os.path.join(
            self.dav3_repo_dir,
            "src",
        )

        if dav3_src_dir not in sys.path:
            sys.path.insert(
                0,
                dav3_src_dir,
            )

        os.environ["DA3_LOG_LEVEL"] = "WARN"

        from depth_anything_3.api import DepthAnything3

        self.dav3 = DepthAnything3.from_pretrained(
            self.model_dir,
        ).eval()

        for p in self.dav3.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, img):
        """
        Args:
            img: (B, 3, Hd, Wd), float RGB in [0, 1].

        Returns:
            z_depth: (B, Hd, Wd), relative/model-scale z-depth.
        """

        if img.ndim != 4 or img.shape[1] != 3:
            raise ValueError(
                f"Expected img shape (B, 3, Hd, Wd), got {tuple(img.shape)}"
            )

        device = img.device

        img = img.float()

        B, _, Hd, Wd = img.shape

        depths = []

        for i in range(B):
            img_i = (
                img[i]
                .permute(1, 2, 0)
                .detach()
                .cpu()
                .numpy()
            )

            img_i = np.clip(
                img_i * 255.0,
                0,
                255,
            ).astype(np.uint8)

            pred = self.dav3.inference(
                image=[img_i],
                process_res=self.process_res,
                process_res_method="upper_bound_resize",
            )

            depth_i = torch.from_numpy(
                pred.depth
            ).to(
                device=device,
                dtype=torch.float32,
                non_blocking=True,
            )

            depth_i = F.interpolate(
                depth_i[:, None],
                size=(Hd, Wd),
                mode="nearest",
            )[:, 0]

            depths.append(depth_i)

        return torch.cat(
            depths,
            dim=0,
        )


# smoke test
if __name__ == "__main__":

    from external_repos.repo_paths import DA3_ROOT

    dav3_repo_dir = str(DA3_ROOT)
    model_dir = str(DA3_ROOT / "checkpoints" / "DA3-LARGE-1.1")

    device = "cuda:0"

    net = DAV3(
        dav3_repo_dir,
        model_dir,
    )
    net = net.to(device)

    B = 2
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