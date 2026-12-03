# ours_enhancer_pipeline.py

from pathlib import Path

import torch

from method.ours_standalone.ours_bmk_pipeline import OursStandaloneBenchmarkPipeline

class OursEnhancerBenchmarkPipeline(OursStandaloneBenchmarkPipeline):
    def __init__(
        self,
        ds_path : Path,
        regressor : str,
        depth_pro_repo_dir : Path,
        dav3_repo_dir : Path,
        dav3_model_dir : Path,
        moge2_repo_dir : Path,
        moge2_ckpt_path : str,
        batch_size : int,
        num_workers : int,
        use_torch_compile : bool,
        tree_depth : int,
        tree_width : int,
        Hn : int,
        Wn : int,
        backbone : str,
        dino_repo_dir : str,
        dino_ckpt_path : str | None,
        ours_ckpt_path : str,
        P : int,
        D : int,
        K : int,
        min_e_depth : float,
        max_e_depth : float,
        channels_last : bool,
        boundary_metrics : bool,
    ):
        super().__init__(
            ds_path=ds_path,
            tree_depth=tree_depth,
            tree_width=tree_width,
            Hn=Hn,
            Wn=Wn,
            backbone=backbone,
            dino_repo_dir=dino_repo_dir,
            dino_ckpt_path=dino_ckpt_path,
            dav3_repo_dir=dav3_repo_dir,
            dav3_model_dir=dav3_model_dir,
            ours_ckpt_path=ours_ckpt_path,
            P=P,
            D=D,
            K=K,
            min_e_depth=min_e_depth,
            max_e_depth=max_e_depth,
            use_torch_compile=use_torch_compile,
            channels_last=channels_last,
            batch_size=batch_size,
            num_workers=num_workers,
            boundary_metrics=boundary_metrics,
        )
        self.method_name = f"ours_enhancer_{regressor}"

        valid_regressors = [
            "depth_pro",
            "dav3",
            "moge2",
        ]

        assert regressor in valid_regressors

        if regressor == "depth_pro":
            from method.depth_pro.depth_pro_network import DepthPro

            self.query_net = DepthPro(
                depth_pro_repo_dir,
            )

            self.query_uses_rays = True

        elif regressor == "dav3":
            from method.dav3.dav3_network import DAV3

            self.query_net = DAV3(
                dav3_repo_dir=dav3_repo_dir,
                model_dir=dav3_model_dir,
            )

            self.query_uses_rays = False

        elif regressor == "moge2":
            from method.moge2.moge2_network import MoGe2

            self.query_net = MoGe2(
                moge2_repo_dir=moge2_repo_dir,
                ckpt_path=moge2_ckpt_path,
            )

            self.query_uses_rays = False

        self.query_net = self.query_net.to(
            self.device
        )
        self.query_net.eval()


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
            img_orig,
            rays_orig,
            img_resized,
            rays_resized,
        ) = (
            img_orig.to(
                self.device,
                non_blocking=True
            ),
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
        _,_,Hn,Wn = img_resized.shape

        query_img = img_orig.permute(0,3,1,2)

        if self.query_uses_rays:
            query_z_depth = self.query_net(
                query_img,
                rays_orig,
            )
        else:
            query_z_depth = self.query_net(
                query_img,
            )

        rays_planar = (
            rays_orig / rays_orig[:,:,:,2][...,None]
        )

        query_pmap = (
            query_z_depth[...,None]
            * rays_planar
        )

        query_e_depth = torch.linalg.norm(
            query_pmap,
            dim=-1,
        )

        del query_pmap

        query_e_depth = torch.nn.functional.interpolate(
            query_e_depth[:,None],
            size=(Hn,Wn),
            mode="nearest",
        )[:,0]

        features = self.backbone(
            img_resized,
            rays_resized,
        )

        pred_e_depth = self.head.infer_e_depth(
            features,
            rays_resized,
            return_intermediary_preds=False,
            query_e_depth=query_e_depth,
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
        _,_,Hn,Wn = img_resized.shape
        with torch.no_grad():

            query_img = img_orig.permute(0,3,1,2)

            if self.query_uses_rays:
                query_z_depth = self.query_net(
                    query_img,
                    rays_orig,
                )
            else:
                query_z_depth = self.query_net(
                    query_img,
                )

            rays_planar = (
                rays_orig / rays_orig[:,:,:,2][...,None]
            ) # (B,Hd,Wd,3)

            query_pmap = query_z_depth[...,None] * rays_planar

            query_e_depth = torch.linalg.norm(
                query_pmap,
                dim=-1,
            ) # (B,Hd,Wd)

            del query_pmap

            query_e_depth = torch.nn.functional.interpolate(
                query_e_depth[:, None],   # (B,1,Hd,Wd)
                size=(Hn, Wn),
                mode="nearest",
            )[:, 0] # (B,Hn,Wn)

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
                    query_e_depth=query_e_depth,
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
                    query_e_depth=query_e_depth,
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

    import method.ours_standalone.ours_standalone_config as main_cfg
    import method.ours_enhancer.ours_enhancer_config as enhancer_cfg
    from data_processing.config import (
        format_paths, nyuv2_name, wmg_indoor_name
    )

    #ds_path = format_paths[nyuv2_name]["fmt"]
    ds_path = format_paths[wmg_indoor_name]["fmt"]

    valid_regressors = [
        "dav3",
        "depth_pro",
        "moge2",
    ]

    regressor = valid_regressors[2]

    pipeline = OursEnhancerBenchmarkPipeline(
        ds_path            = ds_path,
        regressor          = regressor,
        depth_pro_repo_dir = enhancer_cfg.depth_pro_repo_dir,
        dav3_repo_dir      = enhancer_cfg.dav3_repo_dir,
        dav3_model_dir     = enhancer_cfg.dav3_model_dir,
        moge2_repo_dir     = enhancer_cfg.moge2_repo_dir,
        moge2_ckpt_path    = enhancer_cfg.moge2_ckpt_path,
        batch_size         = enhancer_cfg.batch_size,
        num_workers        = enhancer_cfg.num_workers,
        use_torch_compile  = enhancer_cfg.use_torch_compile,
        tree_depth         = main_cfg.tree_depth,
        tree_width         = main_cfg.tree_width,
        Hn                 = main_cfg.Hn,
        Wn                 = main_cfg.Wn,
        backbone           = main_cfg.backbone,
        dino_repo_dir      = main_cfg.dino_repo_dir,
        dino_ckpt_path     = main_cfg.dino_ckpt_path,
        ours_ckpt_path     = main_cfg.inference_ckpt_path,
        P                  = main_cfg.P,
        D                  = main_cfg.D,
        K                  = main_cfg.K,
        min_e_depth        = main_cfg.min_e_depth,
        max_e_depth        = main_cfg.max_e_depth,
        channels_last      = main_cfg.channels_last,
        boundary_metrics   = False,
    )

    global_metrics = pipeline.evaluate()
