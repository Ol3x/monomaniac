# dav3_pipeline.py

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pipeline.benchmark_pipeline import BenchmarkPipeline
from method.dav3.dav3_dataset import DAV3Dataset
from method.dav3.dav3_network import DAV3


class DAV3Pipeline(BenchmarkPipeline):
    def __init__(
            self,
            ds_path : Path,
            batch_size : int,
            num_workers : int,
            dav3_repo_dir : Path,
            model_dir : Path,
            process_res : int,
            tree_depth : int,
            tree_width : int,
            boundary_metrics : bool,
    ):
        super().__init__(
            boundary_metrics=boundary_metrics,
        )

        self.method_name = "DAV3"

        self.dataset = DAV3Dataset(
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

        self.net = DAV3(
            dav3_repo_dir=dav3_repo_dir,
            model_dir=model_dir,
            process_res=process_res,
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
            pred_z_depth = self.net(
                img
            )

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

    import method.dav3.dav3_config as cfg

    from data_processing.config import (
        format_paths,
        nyuv2_name,
        wmg_indoor_name,
    )

    #ds_path = format_paths[nyuv2_name]["fmt"]
    ds_path = format_paths[wmg_indoor_name]["fmt"]

    pipeline = DAV3Pipeline(
        ds_path          = ds_path,
        batch_size       = cfg.global_batch_size,
        num_workers      = cfg.num_workers,
        dav3_repo_dir    = cfg.dav3_repo_dir,
        model_dir        = cfg.model_dir,
        process_res      = cfg.process_res,
        tree_depth       = cfg.tree_depth,
        tree_width       = cfg.tree_width,
        boundary_metrics = True,
    )

    metrics = pipeline.evaluate()