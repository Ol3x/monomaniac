# ours_standalone_bmk_pipeline.py

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pipeline.benchmark_pipeline import BenchmarkPipeline
from method.ours_standalone.ours_standalone_network_head import PaINHead
from method.ours_standalone.ours_bmk_dataset import OursBmkDataset
from network.dinov3_with_rays import DinoV3WithRays
from network.dav3_with_rays import DAV3WithRays

class OursStandaloneBenchmarkPipeline(BenchmarkPipeline):
    def __init__(
        self,
        ds_path : Path | None,
        tree_depth : int,
        tree_width : int,
        Hn : int,
        Wn : int,
        backbone : str,
        dino_repo_dir : str,
        dino_ckpt_path : str | None,
        dav3_repo_dir : str,
        dav3_model_dir : str | None,
        ours_ckpt_path : str,
        P : int,
        D : int,
        K : int,
        min_e_depth : float,
        max_e_depth : float,
        use_torch_compile : bool,
        channels_last : bool,
        batch_size : int,
        num_workers : int,
        boundary_metrics : bool,
    ):
        super().__init__(boundary_metrics = boundary_metrics)
        self.method_name = "ours_standalone"
        if ds_path is not None:
            self.dataset = OursBmkDataset(
                ds_path=ds_path,
                tree_depth=tree_depth,
                tree_width=tree_width,
                Hn=Hn,
                Wn=Wn,
            )
            self.loader = DataLoader(
                dataset = self.dataset,
                batch_size = batch_size,
                num_workers = num_workers,
                pin_memory = True,
                drop_last = False,
                prefetch_factor = None,
                shuffle=False,
            )

        if backbone.startswith("dinov3_"):
            self.backbone = DinoV3WithRays(
                repo_dir=dino_repo_dir,
                ckpt_path=dino_ckpt_path,
                variant=backbone,
            )

        elif backbone.startswith("dav3_"):
            self.backbone = DAV3WithRays(
                dav3_repo_dir,
                dav3_model_dir,
            )

        else:
            raise ValueError(
                f"Unknown backbone: {backbone}"
            )

        self.head = PaINHead(
            Hn, Wn, P, D, K, min_e_depth, max_e_depth,
        )

        self.channels_last = channels_last

        ckpt = torch.load(
            ours_ckpt_path,
            map_location="cpu",
            weights_only=True,
        )

        self.head.load_state_dict(ckpt["head"])
        self.backbone.load_state_dict(ckpt["vit"])
        print(f"Loaded ckpt from {ours_ckpt_path}")

        self.backbone.eval()
        self.head.eval()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.backbone = self.backbone.to(self.device)
        self.head = self.head.to(self.device)

        if channels_last:
            self.backbone = self.backbone.to(
                memory_format=torch.channels_last,
            )
            self.head = self.head.to(
                memory_format=torch.channels_last,
            )

        if use_torch_compile:
            self.backbone = torch.compile(
                self.backbone,
                mode="default",
                dynamic=False,
            )
            self.head = torch.compile(
                self.head,
                mode="default",
                dynamic=False,
            )

    @torch.no_grad()
    def inference_step(self, batch):
        (
            img_orig,
            _,
            rays_orig,
            _,
            img_resized,
            rays_resized,
        ) = batch

        if self.channels_last:
            img_resized = img_resized.contiguous(
                memory_format=torch.channels_last,
            )
            rays_resized = rays_resized.contiguous(
                memory_format=torch.channels_last,
            )

        (
            rays_orig,
            img_resized,
            rays_resized,
        ) = (
            rays_orig.to(
                self.device,
                non_blocking=True
            ),
            img_resized.to(
                self.device,
                non_blocking=True
            ),
            rays_resized.to(
                self.device,
                non_blocking=True
            ),
        )

        _,Hd,Wd,_ = img_orig.shape

        features = self.backbone(
            img_resized,
            rays_resized,
        )

        pred_e_depth = self.head.infer_e_depth(
            features,
            rays_resized,
            return_intermediary_preds=False,
        )

        pred_e_depth = self.head.resize_to_data_resolution(
            e_depth=pred_e_depth,
            Hd=Hd,
            Wd=Wd,
        )

        pred_pmap = (
            rays_orig
            * pred_e_depth[...,None]
        )

        return pred_pmap

    def step(self, batch, return_arrays=False):
        (
            img_orig, 
            targ_e_depth, 
            rays_orig, 
            valid,
            img_resized,
            rays_resized,
        ) = batch

        if self.channels_last:
            img_resized = img_resized.contiguous(
                memory_format=torch.channels_last,
            )
            rays_resized = rays_resized.contiguous(
                memory_format=torch.channels_last,
            )

        (
            img_orig,     # (B,Hd,Wd,3)
            targ_e_depth, # (B,Hd,Wd)
            rays_orig,    # (B,Hd,Wd,3)
            valid,        # (B,Hd,Wd)
            img_resized,  # (B,3,Hn,Wn)
            rays_resized, # (B,3,Hn,Wn)
        ) = (
            img_orig.to(
                self.device,
                non_blocking=True
            ), 
            targ_e_depth.to(
                self.device,
                non_blocking=True
            ), 
            rays_orig.to(
                self.device,
                non_blocking=True
            ), 
            valid.to(
                self.device,
                non_blocking=True
            ),
            img_resized.to(
                self.device,
                non_blocking=True
            ),
            rays_resized.to(
                self.device,
                non_blocking=True
            ),
        )

        _,Hd,Wd,_ = img_orig.shape

        with torch.no_grad():
            features = self.backbone(
                img_resized,  # (B,3,Hn,Wn)
                rays_resized, # (B,3,Hn,Wn)
            ) # (B,Np,D)

            if return_arrays:
                (
                    pred_e_depth,
                    _,
                    _,
                    pred_horiz,
                    pred_verti,
                    pred_inst,
                    pred_horiz_pix,
                    pred_verti_pix,
                ) = self.head.infer_e_depth(
                    features,
                    rays_resized,
                    return_intermediary_preds=True,
                )

                pred_pmap_native = (
                    pred_e_depth[:,None]
                    * rays_resized
                ).permute(0,2,3,1)

                graph_nodes, graph_edges = self.head.infer_graph(
                    pred_horiz,
                    pred_verti,
                    pred_inst,
                    pred_pmap_native,
                )

                mesh_verts, mesh_faces = self.head.infer_mesh(
                    pred_horiz,
                    pred_verti,
                    pred_inst,
                    pred_pmap_native,
                )

            else:
                pred_e_depth = self.head.infer_e_depth(
                    features,     # (B,Np,D)
                    rays_resized, # (B,3,Hn,Wn)
                    return_intermediary_preds=False,
                ) # (B,Hn,Wn)

            pred_e_depth = self.head.resize_to_data_resolution(
                e_depth=pred_e_depth, # (B,Hn,Wn)
                Hd=Hd,
                Wd=Wd,
            ) # (B,Hd,Wd)

            pred_pmap = rays_orig * pred_e_depth[...,None] # (B,Hd,Wd,3)
            targ_pmap = rays_orig * targ_e_depth[...,None] # (B,Hd,Wd,3)

            pred_z_depth = pred_pmap[...,2]                # (B,Hd,Wd)
            targ_z_depth = targ_pmap[...,2]                # (B,Hd,Wd)

        batch_metrics = self.compute_metrics(
            pred_z_depth, 
            targ_z_depth, 
            targ_pmap,
            rays_orig, 
            valid,
        )
        if not return_arrays:
            return batch_metrics
        else:
            return (
                batch_metrics,
                rays_orig,
                img_orig,
                pred_z_depth,
                targ_z_depth,
                targ_pmap,
                valid,
                {
                    "graph_nodes": graph_nodes,
                    "graph_edges": graph_edges,
                    "pixel_inst": pred_inst,
                    "mesh_verts": mesh_verts,
                    "mesh_faces": mesh_faces,
                    "horiz_pix": pred_horiz_pix,
                    "verti_pix": pred_verti_pix,
                },
            )

# smoke test
if __name__ == "__main__":

    import method.ours_standalone.ours_standalone_config as cfg
    from data_processing.config import (
        format_paths, nyuv2_name, wmg_indoor_name, diode_name,
    )

    #ds_path = format_paths[nyuv2_name]["fmt"]
    #ds_path = format_paths[wmg_indoor_name]["fmt"]
    ds_path = format_paths[diode_name]["fmt"]
   
    pipeline = OursStandaloneBenchmarkPipeline(
        ds_path           = ds_path,
        tree_depth        = cfg.tree_depth,
        tree_width        = cfg.tree_width,
        Hn                = cfg.Hn,
        Wn                = cfg.Wn,
        backbone          = cfg.backbone,
        dino_repo_dir     = cfg.dino_repo_dir,
        dino_ckpt_path    = cfg.dino_ckpt_path,
        dav3_repo_dir     = cfg.dav3_repo_dir,
        dav3_model_dir    = cfg.dav3_model_dir,
        ours_ckpt_path    = cfg.inference_ckpt_path,
        P                 = cfg.P,
        D                 = cfg.D,
        K                 = cfg.K,
        min_e_depth       = cfg.min_e_depth,
        max_e_depth       = cfg.max_e_depth,
        use_torch_compile = False,
        channels_last     = cfg.channels_last,
        batch_size        = cfg.global_batch_size,
        num_workers       = cfg.num_workers,
        boundary_metrics  = True,
    )

    test_benchmark=False
    if test_benchmark:
        global_metrics = pipeline.evaluate()

    test_run_viz=True
    if test_run_viz:
        pipeline.run_viz(
            max_samples = 8,
            laplacian = False,
            out_dir = Path("debug"),
        )