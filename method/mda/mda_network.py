# mda_network.py

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision.transforms.functional import to_pil_image

class MDA(nn.Module):
    def __init__(
        self, 
        mda_repo_dir, 
        model_name="mda_mog_sky_l2", 
        use_sky_mask=True,
    ):
        super().__init__()

        self.mda_repo_dir = os.path.abspath(mda_repo_dir)
        self.model_name = model_name
        self.use_sky_mask = use_sky_mask
        self.patch_size = 14

        if self.mda_repo_dir not in sys.path:
            sys.path.insert(0, self.mda_repo_dir)

        old_cwd = os.getcwd()
        try:
            os.chdir(self.mda_repo_dir)

            from src.testing.utils.model_choice import choose_model

            loaded = choose_model(model_name)
        finally:
            os.chdir(old_cwd)

        self.mda = loaded.model.eval()
        self.patch_size = loaded.patch_size
        self.img_norm = loaded.img_norm
        self.inference_size = 512

        for p in self.mda.parameters():
            p.requires_grad_(False)

    def _preprocess_img(self, img):
        """
        Args:
            img: (3, Hd, Wd), float RGB in [0,1]

        Returns:
            img: (1,3,H,W), official MDA-preprocessed image
        """
        img = to_pil_image(
            img.detach().cpu()
        )

        src_long_edge = max(img.size)

        if src_long_edge > self.inference_size:
            interp = Image.LANCZOS
        else:
            interp = Image.BICUBIC

        new_size = tuple(
            int(
                round(
                    x
                    * self.inference_size
                    / src_long_edge
                )
            )
            for x in img.size
        )

        img = img.resize(
            new_size,
            interp,
        )

        w, h = img.size
        cx = w // 2
        cy = h // 2

        halfw = (
            ((2 * cx) // self.patch_size)
            * (self.patch_size // 2)
        )
        halfh = (
            ((2 * cy) // self.patch_size)
            * (self.patch_size // 2)
        )

        img = img.resize(
            (
                2 * halfw,
                2 * halfh,
            ),
            Image.LANCZOS,
        )

        img = self.img_norm(img)[None]

        return img

    def _make_views(self, img):
        # img is (B, 3, H, W), where B is independent monocular batch
        b, _, h, w = img.shape

        eye = torch.eye(4, device=img.device, dtype=img.dtype).unsqueeze(0).repeat(b, 1, 1)

        view = {
            "img": img,
            "ray_map": torch.full(
                (b, 6, h, w),
                torch.nan,
                device=img.device,
                dtype=img.dtype,
            ),
            "true_shape": torch.tensor(
                [[h, w]],
                device=img.device,
                dtype=torch.int32,
            ).repeat(b, 1),
            "idx": 0,
            "instance": "0",
            "camera_pose": eye,
            "img_mask": torch.ones(b, device=img.device, dtype=torch.bool),
            "ray_mask": torch.zeros(b, device=img.device, dtype=torch.bool),
            "update": torch.ones(b, device=img.device, dtype=torch.bool),
            "reset": torch.zeros(b, device=img.device, dtype=torch.bool),
        }

        return [view]

    @torch.no_grad()
    def forward(self, img):
      """
      Args:
          img: (B, 3, Hd, Wd), float RGB in [0, 1].
               B is an independent monocular batch.

      Returns:
          z_depth: (B, Hd, Wd), relative/model-scale z-depth.
      """
      if img.ndim != 4 or img.shape[1] != 3:
          raise ValueError(f"Expected img shape (B, 3, Hd, Wd), got {tuple(img.shape)}")

      device = img.device

      img = img.float()

      B, _, Hd, Wd = img.shape

      depths = []

      for i in range(B):
          img_i = self._preprocess_img(
              img[i]
          ).to(
              device=device,
              non_blocking=True,
          )

          views = self._make_views(img_i)

          # Do not wrap this in torch.inference_mode(); MDA's logl2 mode selection
          # uses a tiny internal LBFGS optimization.
          pred = self.mda.inference(
              views,
              device,
              cam_inp=False,
              gt_cam_output=False,
              output_normalize=False,
              use_sky_mask=self.use_sky_mask,
          )

          depth_i = pred["depth"][:, 0].float()

          depth_i = F.interpolate(
              depth_i[:,None],
              size=(Hd,Wd),
              mode="nearest",
          )[:,0]

          depths.append(depth_i)

      return torch.cat(depths, dim=0)

# smoke test
if __name__ == "__main__":

    from external_repos.repo_paths import MDA_ROOT

    mda_repo_dir = str(MDA_ROOT)
    device = "cuda:0"

    net = MDA(mda_repo_dir)
    net = net.to(device)

    B = 4
    C = 3
    Hd = 768
    Wd = 1024

    img = torch.rand(B, C, Hd, Wd, device=device)

    z_depth = net(img)

    assert z_depth.shape == (B, Hd, Wd)
    assert torch.isfinite(z_depth).all()

    B = 1
    img = torch.rand(B, C, Hd, Wd, device=device)

    z_depth = net(img)

    assert z_depth.shape == (B, Hd, Wd)
    assert torch.isfinite(z_depth).all()

    print("Smoke test passed")