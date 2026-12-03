# dav2_network.py

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

class DAV2(nn.Module):
    def __init__(
            self, 
            repo_dir : str, 
            ckpt_path : str,
            encoder : str,
    ):
        super().__init__()
        sys.path.insert(0, str(repo_dir))
        from depth_anything_v2.dpt import DepthAnythingV2

        assert encoder in ['vits', 'vitb', 'vitl', 'vitg']

        self.input_size = 518

        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }

        self.net = DepthAnythingV2(**model_configs[encoder])
        self.net.load_state_dict(
            torch.load(
                ckpt_path,
                map_location='cpu',
            )
        )
        self.net.eval()

    @staticmethod
    def _constrain_to_multiple_of(x, multiple_of=14, min_val=0, max_val=None):
        y = int(round(x / multiple_of) * multiple_of)

        if max_val is not None and y > max_val:
            y = int((x // multiple_of) * multiple_of)

        if y < min_val:
            y = int(((x + multiple_of - 1) // multiple_of) * multiple_of)

        return y

    @classmethod
    def _dav2_get_size(
        cls,
        width: int,
        height: int,
        input_size: int = 518,
        multiple_of: int = 14,
    ):
        """
        Matches DepthAnythingV2 Resize(
            width=input_size,
            height=input_size,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method='lower_bound',
        )
        """
        target_width = input_size
        target_height = input_size

        scale_height = target_height / height
        scale_width = target_width / width

        # lower_bound + keep_aspect_ratio=True:
        # scale so that BOTH resized dimensions are >= input_size
        if scale_width > scale_height:
            scale_height = scale_width
        else:
            scale_width = scale_height

        new_height = cls._constrain_to_multiple_of(
            scale_height * height,
            multiple_of=multiple_of,
            min_val=target_height,
        )
        new_width = cls._constrain_to_multiple_of(
            scale_width * width,
            multiple_of=multiple_of,
            min_val=target_width,
        )

        return new_height, new_width

    def preprocess_img(self, img: torch.Tensor, input_size: int | None = None):
        """
        Args:
            img:
                Tensor of shape (B, 3, Hd, Wd), RGB order, values in [0, 1].
            input_size:
                DAV2 input size. Default 518 for vitl.

        Returns:
            img:
                Tensor of shape (B, 3, Hn, Wn), normalized.
            orig_size:
                Tuple (Hd, Wd), useful for resizing depth back to original size.
        """
        if input_size is None:
            input_size = self.input_size

        if img.ndim != 4:
            raise ValueError(f"Expected img with shape (B, C, H, W), got {img.shape}")

        if img.shape[1] != 3:
            raise ValueError(f"Expected 3 RGB channels, got {img.shape[1]}")

        _, _, Hd, Wd = img.shape

        Hn, Wn = self._dav2_get_size(
            width=Wd,
            height=Hd,
            input_size=input_size,
            multiple_of=14,
        )

        # Closest PyTorch equivalent to cv2.resize(..., interpolation=cv2.INTER_CUBIC)
        img = F.interpolate(
            img,
            size=(Hn, Wn),
            mode="bicubic",
            align_corners=False,
        )

        mean = img.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = img.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        img = (img - mean) / std

        return img.contiguous(), Hd, Wd


    @torch.inference_mode()
    def forward(self, img):
        """
        Args:
            img:
                Tensor of shape (B, 3, Hd, Wd), RGB order, values in [0, 1].
        Returns:
            rel_inv_z_depth:
                Tensor of shape (B,Hd,Wd) with relative inverse z-depth values.
        """
        img, Hd, Wd = self.preprocess_img(img)
        rel_inv_z_depth = self.net(img)

        rel_inv_z_depth = F.interpolate(
            rel_inv_z_depth[:, None], # (B,1,Hn,Wn)
            size=(Hd, Wd),
            mode="nearest",
        ).squeeze(1)

        return rel_inv_z_depth

# smoke test
if __name__ == "__main__":

    from pathlib import Path
    from external_repos.repo_paths import DA2_ROOT

    repo_dir  = DA2_ROOT
    ckpt_path = Path("checkpoints/depth_anything_v2_vitl.pth")
    encoder = "vitl"
    device = "cuda:0"

    dav2 = DAV2(
        repo_dir=repo_dir,
        ckpt_path=ckpt_path,
        encoder=encoder,
    )

    dav2 = dav2.to(device)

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

    rel_inv_z_depth = dav2(img)

    assert rel_inv_z_depth.shape == (
        B,
        Hd,
        Wd,
    )

    assert torch.isfinite(
        rel_inv_z_depth
    ).all()

    B = 1

    img = torch.rand(
        B,
        C,
        Hd,
        Wd,
        device=device,
    )

    rel_inv_z_depth = dav2(img)

    assert rel_inv_z_depth.shape == (
        B,
        Hd,
        Wd,
    )

    assert torch.isfinite(
        rel_inv_z_depth
    ).all()

    print("Smoke test passed")