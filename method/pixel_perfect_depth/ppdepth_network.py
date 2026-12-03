# ppdepth_network.py
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from sklearn.linear_model import RANSACRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

class PixelPerfectDepth(nn.Module):
    def __init__(self, 
            repo_dir, 
            ckpt_path, 
            semantics_ckpt_path,
            moge2_ckpt_path,
            use_ransac_with_moge_to_get_metric_depth,
    ):
        super().__init__()
        sys.path.insert(0, str(repo_dir))
        from ppd.models.ppd import PixelPerfectDepth
        from ppd.moge.model.v2 import MoGeModel 

        self.Hn = 768
        self.Wn = 1024

        self.use_ransac_with_moge_to_get_metric_depth = use_ransac_with_moge_to_get_metric_depth

        semantics_model = 'MoGe2'
        sampling_steps = 4
        if use_ransac_with_moge_to_get_metric_depth:
            self.moge = MoGeModel.from_pretrained(
                moge2_ckpt_path,
            ).eval()

        self.ppd = PixelPerfectDepth(
            semantics_model=semantics_model, 
            semantics_pth=semantics_ckpt_path, 
            sampling_steps=sampling_steps
        )
        self.ppd.load_state_dict(
            torch.load(ckpt_path, map_location='cpu'), 
            strict=False,
        )
        self.ppd.eval()

    @torch.no_grad()
    def recover_metric_depth_ransac(self, pred, gt, mask, log=True):
        degree = 1
        poly_features = PolynomialFeatures(degree=degree, include_bias=False)
        ransac = RANSACRegressor(max_trials=1000)
        model = make_pipeline(poly_features, ransac)
        pred = pred.cpu().numpy().astype(np.float32)
        gt = gt.astype(np.float32)

        mask_gt = gt[mask].astype(np.float32)
        ori_mask_gt = mask_gt
        mask_pred = pred[mask].astype(np.float32)

        ## depth -> log depth
        mask_gt = np.log(mask_gt + 1.)

        try:
            model.fit(mask_pred[:, None], mask_gt[:, None])
            a, b = model.named_steps['ransacregressor'].estimator_.coef_, model.named_steps['ransacregressor'].estimator_.intercept_
            a = a.item()
            b = b.item()
        except:
            a, b = 1, 0
            
        if a > 0:
            pred_metric = a * pred + b
        else:
            pred_mean = np.mean(mask_pred)
            gt_mean = np.mean(mask_gt)
            pred_metric = pred * (gt_mean / pred_mean)

        ## log depth -> depth
        pred_metric = np.exp(pred_metric) - 1.
        pred_metric = np.clip(pred_metric, 1e-3, np.max(ori_mask_gt))

        return pred_metric


    def resize_keep_aspect(
            self,
            image,
    ):
        _,_, ori_h, ori_w = image.shape
        tar_w, tar_h = 1024, 768
        ori_area = ori_h * ori_w
        tar_area = tar_h * tar_w
        scale = scale = (tar_area / ori_area) ** 0.5
        resize_h = ori_h * scale
        resize_w = ori_w * scale
        resize_h = max(16, int(round(resize_h / 16)) * 16)
        resize_w = max(16, int(round(resize_w / 16)) * 16)

        if scale < 1:
            # cv2.INTER_AREA equivalent-ish for downsampling
            image= F.interpolate(
                image,
                size=(resize_h, resize_w),
                mode="area",
            )
        else:
            # cv2.INTER_CUBIC equivalent-ish for upsampling
            image = F.interpolate(
                image,
                size=(resize_h, resize_w),
                mode="bicubic",
                align_corners=False,
            )

        return image

    def resize_to_data_resolution(
            self, 
            z_depth: torch.Tensor,
            Hd : int,
            Wd : int,
    ) -> torch.tensor:
        # authors originally use bilinear interpolation, but using nearest
        #  improves boundaries quality and diminishes the number of flying pixels when resizing
        z_depth = F.interpolate(z_depth, size=(Hd, Wd), mode="nearest") # mode='bilinear', align_corners=False
        z_depth = z_depth.squeeze(1)
        return z_depth

    @torch.inference_mode()
    def forward(self, img):
        """
        img :     (B,C,Hd,Wd)
        ray_dir : (B,Hd,Wd,3)
        Hd,Wd : input data resolution
        Hn,Wn : ppdepth internal resolution
        """

        Hd,Wd = img.shape[2:]
        img = self.resize_keep_aspect(img)   # (B,3,Hn,Wn)

        autocast_dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )

        with torch.autocast(
            device_type=img.device.type,
            dtype=autocast_dtype,
        ):
            z_depth = self.ppd.forward_test(img) # (B,1,Hn,Wn)

        if self.use_ransac_with_moge_to_get_metric_depth:
            moge_z_depth, mask, _ = self.moge.infer(img)
            moge_z_depth[~mask] = moge_z_depth[mask].max()
            z_depth = self.recover_metric_depth_ransac(
                z_depth.squeeze(1), 
                moge_z_depth, 
                mask,
            ) # (B,Hn,Wn)

            z_depth = torch.tensor(
                z_depth,
                device=img.device,
            ).unsqueeze(1) # (B,1,Hn,Wn)

        z_depth = self.resize_to_data_resolution(
            z_depth,
            Hd,
            Wd,
        ) # (B,Hd,Wd)

        return z_depth

# smoke test
if __name__ == "__main__":

    from external_repos.repo_paths import PPD_ROOT

    repo_dir = PPD_ROOT
    ckpt_path           = "checkpoints/ppd_with_moge2.pt"
    semantics_ckpt_path = "checkpoints/moge2.pt"
    moge2_ckpt_path     = semantics_ckpt_path
    use_ransac_with_moge_to_get_metric_depth = False

    device = "cuda:0"

    net = PixelPerfectDepth(
        repo_dir, 
        ckpt_path, 
        semantics_ckpt_path,
        moge2_ckpt_path,
        use_ransac_with_moge_to_get_metric_depth,
    )
    net = net.to(device)

    B = 4
    C = 3
    H = 768
    W = 1024

    img = torch.rand(B,C,H,W).to(device)
    z_depth = net(img)

    assert z_depth.shape == (B,H,W)
    assert torch.isfinite(z_depth).all()

    print(f"z_depth.min() : {z_depth.min()}")
    print(f"z_depth.max() : {z_depth.max()}")