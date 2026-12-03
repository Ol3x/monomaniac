# ppdepth_metric_pcd_inference_pipeline.py

from pathlib import Path

import torch

from method.pixel_perfect_depth.ppdepth_pipeline import (
    PPDepthPipeline,
)

from functional.scale_shift_invariance import (
    optimal_scale_shift_flat_masked,
)


class PPDMetricPcdInferencePipeline(PPDepthPipeline):
    def __init__(
            self,
            ds_path : Path,
            batch_size : int,
            num_workers : int,
            ppdepth_repo_dir : Path,
            ckpt_path : Path,
            semantics_ckpt_path : Path,
            moge2_ckpt_path : Path,
            tree_depth : int,
            tree_width : int,
            boundary_metrics : bool,
    ):
        super().__init__(
            ds_path=ds_path,
            batch_size=batch_size,
            num_workers=num_workers,
            ppdepth_repo_dir=ppdepth_repo_dir,
            ckpt_path=ckpt_path,
            semantics_ckpt_path=semantics_ckpt_path,
            moge2_ckpt_path=moge2_ckpt_path,
            tree_depth=tree_depth,
            tree_width=tree_width,
            use_ransac_with_moge_to_get_metric_depth=False,
            boundary_metrics=boundary_metrics,
        )

        from ppd.moge.model.v2 import MoGeModel

        self.moge = MoGeModel.from_pretrained(
            moge2_ckpt_path,
        ).eval().to(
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

        moge_z_depth, moge_valid, _ = (
            self.moge.infer(
                img
            )
        )

        moge_z_depth = torch.as_tensor(
            moge_z_depth,
            device=pred_rel_z_depth.device,
            dtype=pred_rel_z_depth.dtype,
        )

        moge_valid = torch.as_tensor(
            moge_valid,
            device=pred_rel_z_depth.device,
            dtype=torch.bool,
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

    import method.pixel_perfect_depth.ppdepth_config as cfg

    from data_processing.config import (
        format_paths,
        wmg_indoor_name,
    )

    ds_path = format_paths[wmg_indoor_name]["fmt"]

    pipeline = PPDMetricPcdInferencePipeline(
        ds_path             = ds_path,
        batch_size          = 1,
        num_workers         = 0,
        ppdepth_repo_dir    = cfg.ppdepth_repo_dir,
        ckpt_path           = cfg.ckpt_path,
        semantics_ckpt_path = cfg.semantics_ckpt_path,
        moge2_ckpt_path     = cfg.moge2_ckpt_path,
        tree_depth          = cfg.tree_depth,
        tree_width          = cfg.tree_width,
        boundary_metrics    = False,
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