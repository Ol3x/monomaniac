# mda_metric_pcd_inference_pipeline.py

from pathlib import Path

import torch

from method.mda.mda_pipeline import (
    MDAPipeline,
)

from method.moge2.moge2_network import (
    MoGe2,
)

from functional.scale_shift_invariance import (
    optimal_scale_shift_flat_masked,
)


class MDAMetricPcdInferencePipeline(MDAPipeline):
    def __init__(
            self,
            ds_path : Path,
            batch_size : int,
            num_workers : int,
            mda_repo_dir : Path,
            model_name : str,
            use_sky_mask : bool,
            moge2_repo_dir : Path,
            moge2_ckpt_path : Path,
            moge2_resolution_level : int,
            moge2_num_tokens : int,
            moge2_use_fp16 : bool,
            tree_depth : int,
            tree_width : int,
            boundary_metrics : bool,
    ):
        super().__init__(
            ds_path=ds_path,
            batch_size=batch_size,
            num_workers=num_workers,
            mda_repo_dir=mda_repo_dir,
            model_name=model_name,
            use_sky_mask=use_sky_mask,
            tree_depth=tree_depth,
            tree_width=tree_width,
            boundary_metrics=boundary_metrics,
        )

        self.moge2 = MoGe2(
            moge2_repo_dir=moge2_repo_dir,
            ckpt_path=moge2_ckpt_path,
            resolution_level=moge2_resolution_level,
            num_tokens=moge2_num_tokens,
            use_fp16=moge2_use_fp16,
        )

        self.moge2 = self.moge2.to(
            self.device
        )

    @torch.no_grad()
    def inference_step(self, batch):
        (
            img,
            _,
            rays,
            _,
        ) = batch

        img = img.to(
            self.device,
            non_blocking=True,
        )

        rays = rays.to(
            self.device,
            non_blocking=True,
        )

        pred_rel_z_depth = self.net(
            img
        )

        return (
            pred_rel_z_depth,
            img,
            rays,
        )

    @torch.no_grad()
    def alignment_step(self, inference_output):
        (
            pred_rel_z_depth,
            img,
            rays,
        ) = inference_output

        moge_z_depth = self.moge2(
            img
        )

        moge_valid = torch.isfinite(
            moge_z_depth
        )

        B,Hd,Wd = pred_rel_z_depth.shape

        pred_z_depth = optimal_scale_shift_flat_masked(
            pred_rel_z_depth.reshape(B,-1),
            moge_z_depth.reshape(B,-1),
            moge_valid.reshape(B,-1),
        ).reshape(B,Hd,Wd)

        rays_planar = (
            rays
            / rays[...,2][...,None]
        )

        pred_pmap = (
            rays_planar
            * pred_z_depth[...,None]
        )

        return pred_pmap


# Smoke test
if __name__ == "__main__":

    import method.mda.mda_config as mda_cfg
    import method.moge2.moge2_config as moge2_cfg

    from data_processing.config import (
        format_paths,
        wmg_indoor_name,
    )

    ds_path = format_paths[wmg_indoor_name]["fmt"]

    pipeline = MDAMetricPcdInferencePipeline(
        ds_path                = ds_path,
        batch_size             = 1,
        num_workers            = 0,
        mda_repo_dir           = mda_cfg.mda_repo_dir,
        model_name             = mda_cfg.model_name,
        use_sky_mask           = mda_cfg.use_sky_mask,
        moge2_repo_dir         = moge2_cfg.moge2_repo_dir,
        moge2_ckpt_path        = moge2_cfg.ckpt_path,
        moge2_resolution_level = moge2_cfg.resolution_level,
        moge2_num_tokens       = moge2_cfg.num_tokens,
        moge2_use_fp16         = moge2_cfg.use_fp16,
        tree_depth             = mda_cfg.tree_depth,
        tree_width             = mda_cfg.tree_width,
        boundary_metrics       = False,
    )

    batch = next(
        iter(pipeline.loader)
    )

    inference_output = pipeline.inference_step(
        batch
    )

    pred_pmap = pipeline.alignment_step(
        inference_output
    )

    img = batch[0]

    B,_,H,W = img.shape

    assert pred_pmap.shape == (
        B,
        H,
        W,
        3,
    )

    assert torch.isfinite(
        pred_pmap
    ).all()

    print(
        f"pred_pmap.shape : {pred_pmap.shape}"
    )

    print(
        f"pred_pmap.min() : {pred_pmap.min()}"
    )

    print(
        f"pred_pmap.max() : {pred_pmap.max()}"
    )