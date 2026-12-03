# mda_pipeline.py

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pipeline.benchmark_pipeline import BenchmarkPipeline
from method.mda.mda_dataset import MDADataset
from method.mda.mda_network import MDA


class MDAPipeline(BenchmarkPipeline):
    def __init__(
            self,
            ds_path : Path,
            batch_size : int,
            num_workers : int,
            mda_repo_dir : Path,
            model_name : str,
            use_sky_mask : bool,
            tree_depth : int,
            tree_width : int,
            boundary_metrics : bool,
    ):
        super().__init__(
            boundary_metrics=boundary_metrics,
        )

        self.method_name = "MDA"

        self.dataset = MDADataset(
            ds_path=ds_path,
            tree_depth=tree_depth,
            tree_width=tree_width,
        )

        self.loader = DataLoader(
            dataset=self.dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            prefetch_factor=None,
            shuffle=False,
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.net = MDA(
            mda_repo_dir=mda_repo_dir,
            model_name=model_name,
            use_sky_mask=use_sky_mask,
        )

        self.net = self.net.to(self.device)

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

        pred_z_depth = self.net(
            img
        )

        rays_planar = (
            rays
            / rays[...,2][...,None]
        )

        pred_pmap = (
            rays_planar
            * pred_z_depth[...,None]
        )

        return pred_pmap

    def step(
            self,
            batch,
            return_arrays=False,
    ):
        (
            img,
            targ_e_depth,
            rays,
            valid,
        ) = batch

        img = img.to(
            self.device,
            non_blocking=True,
        )

        rays = rays.to(
            self.device,
            non_blocking=True,
        )

        targ_e_depth = targ_e_depth.to(
            self.device,
            non_blocking=True,
        )

        valid = valid.to(
            self.device,
            non_blocking=True,
        )

        with torch.no_grad():
            pred_z_depth = self.net(img)

            targ_pmap = (
                rays
                * targ_e_depth[...,None]
            )

            targ_z_depth = targ_pmap[...,2]

        batch_metrics = self.compute_metrics(
            pred_z_depth,
            targ_z_depth,
            targ_pmap,
            rays,
            valid,
        )

        if not return_arrays:
            return batch_metrics

        else:
            return (
                batch_metrics,
                rays,
                img.permute(0,2,3,1),
                pred_z_depth,
                targ_z_depth,
                targ_pmap,
                valid,
            )

# Smoke test
if __name__ == "__main__":

    import method.mda.mda_config as cfg

    from data_processing.config import (
        format_paths,
        nyuv2_name,
        wmg_indoor_name,
    )

    #ds_path = format_paths[nyuv2_name]["fmt"]
    ds_path = format_paths[wmg_indoor_name]["fmt"]

    pipeline = MDAPipeline(
        ds_path          = ds_path,
        batch_size       = cfg.global_batch_size,
        num_workers      = cfg.num_workers,
        mda_repo_dir     = cfg.mda_repo_dir,
        model_name       = cfg.model_name,
        use_sky_mask     = cfg.use_sky_mask,
        tree_depth       = cfg.tree_depth,
        tree_width       = cfg.tree_width,
        boundary_metrics = True,
    )

    metrics = pipeline.evaluate()