# benchmark_pipeline.py

import time
from pathlib import Path

from tqdm import tqdm
import torch
import numpy as np
import matplotlib.pyplot as plt

from functional.metrics.standard_metrics.metrics import (
    delta_1_masked,
    abs_rel_masked,
)
from functional.metrics.standard_metrics.boundary_canny import (
    boundary_masked_chamfer_with_valid_mask_pmap,
)

from functional.scale_shift_invariance import (
    optimal_scale_shift_flat_masked,
    optimal_scale_flat_masked,
)
from functional.derivatives import order_2, order_2_valid
from utils.depth_to_viz import depth_to_viz

class BenchmarkPipeline:
    def __init__(
            self,
            boundary_metrics : bool,
            prediction_space : str = "z_depth",
    ):
        self.boundary_metrics = boundary_metrics

        assert prediction_space in [
            "z_depth",
            "rel_inv_z_depth",
        ]

        self.prediction_space = prediction_space

        self.inverse_method_max_depth = 100.0 # To avoid DAV2 AbsRel explosion
    
    @staticmethod
    def accumulate(metrics_sum, metrics_count, batch_metrics):
        for k, v in batch_metrics.items():
            v = v["value"].detach()

            finite = torch.isfinite(v)

            if k not in metrics_sum:
                metrics_sum[k] = torch.zeros(
                    (), device=v.device, dtype=v.dtype,
                )
                metrics_count[k] = torch.zeros(
                    (), device=v.device, dtype=torch.long,
                )

            metrics_sum[k] += v[finite].sum()
            metrics_count[k] += finite.sum()
    
    @staticmethod
    def reduce_metrics(metrics_sum, metrics_count):
        return {
            k: {
                "value": (
                    metrics_sum[k] / metrics_count[k]
                ).item() if metrics_count[k].item() > 0 else float("nan"),
                "count": metrics_count[k].item(),
            }
            for k in sorted(metrics_sum)
        }
    
    def compute_metrics(
        self, 
        pred_z_depth, 
        targ_z_depth, 
        targ_pmap,
        rays, 
        valid,
    ):

        pred_z_depth = pred_z_depth.flatten(1) # (B,HdWd)
        targ_z_depth = targ_z_depth.flatten(1) # (B,HdWd)
        valid_flat   = valid.flatten(1)        # (B,HdWd)

        if self.prediction_space == "rel_inv_z_depth":

            rel_inv_z_depth = pred_z_depth

            eps = torch.finfo(
                rel_inv_z_depth.dtype
            ).eps

            min_inv_z_depth = (
                1.0
                / self.inverse_method_max_depth
            )

            targ_inv_z_depth = torch.where(
                valid_flat,
                1.0 / targ_z_depth.clamp_min(eps),
                torch.zeros_like(targ_z_depth),
            )

            scaled_rel_inv_z_depth = optimal_scale_flat_masked(
                rel_inv_z_depth,
                targ_inv_z_depth,
                valid_flat,
            )

            scale_shifted_rel_inv_z_depth = optimal_scale_shift_flat_masked(
                rel_inv_z_depth,
                targ_inv_z_depth,
                valid_flat,
            )

            pred_z_depth = (
                1.0
                / rel_inv_z_depth.clamp_min(min_inv_z_depth)
            )

            scaled_pred_z_depth = (
                1.0
                / scaled_rel_inv_z_depth.clamp_min(min_inv_z_depth)
            )

            scale_shifted_pred_z_depth = (
                1.0
                / scale_shifted_rel_inv_z_depth.clamp_min(min_inv_z_depth)
            )

        else:

            scaled_pred_z_depth = optimal_scale_flat_masked(
                pred_z_depth,
                targ_z_depth,
                valid_flat,
            )

            scale_shifted_pred_z_depth = optimal_scale_shift_flat_masked(
                pred_z_depth,
                targ_z_depth,
                valid_flat,
            ) # (B,HdWd)

        if self.boundary_metrics:

            B,Hd,Wd = valid.shape
            rays_planar = rays / rays[...,2][...,None] # (B,Hd,Wd,3)

            pmap_pred_geometry = (
                rays_planar
                * pred_z_depth.reshape(B,Hd,Wd,1)
            )

            pmap_best_possible_given_rel_depth = (
                rays_planar
                * scale_shifted_pred_z_depth.reshape(B,Hd,Wd,1)
            )

            (
                chamfer_pred_geometry,
                p2t_pred_geometry,
                t2p_pred_geometry,
            ) = boundary_masked_chamfer_with_valid_mask_pmap(
                pmap_pred_geometry,
                targ_pmap,
                valid,
                distance="l2",
                thickness=0,
            )

            (
                chamfer_best_possible,
                p2t_best_possible,
                t2p_best_possible,
            ) = boundary_masked_chamfer_with_valid_mask_pmap(
                pmap_best_possible_given_rel_depth,
                targ_pmap,
                valid,
                distance="l2",
                thickness=0,
            )

        batch_metrics = {
            "delta_1_metric": {
                "value" : delta_1_masked(
                    pred_z_depth,
                    targ_z_depth,
                    valid_flat,
                ),
            },
            "abs_rel_metric": {
                "value" : abs_rel_masked(
                    pred_z_depth,
                    targ_z_depth,
                    valid_flat,
                ),
            },
            "delta_1_scaled": {
                "value" : delta_1_masked(
                    scaled_pred_z_depth,
                    targ_z_depth,
                    valid_flat,
                ),
            },
            "abs_rel_scaled": {
                "value" : abs_rel_masked(
                    scaled_pred_z_depth,
                    targ_z_depth,
                    valid_flat,
                ),
            },
            "delta_1_scale_shift": {
                "value" : delta_1_masked(
                    scale_shifted_pred_z_depth,
                    targ_z_depth,
                    valid_flat,
                ),
            },
            "abs_rel_scale_shift": {
                "value" : abs_rel_masked(
                    scale_shifted_pred_z_depth,
                    targ_z_depth,
                    valid_flat,
                ),
            },
        }

        if self.boundary_metrics:
            batch_metrics.update(
                {
                    "boundary_masked_chamfer_pred_geometry_l2_t0": {
                        "value": chamfer_pred_geometry,
                    },
                    "boundary_masked_t2p_pred_geometry_l2_t0": {
                        "value": t2p_pred_geometry,
                    },
                    "boundary_masked_p2t_pred_geometry_l2_t0": {
                        "value": p2t_pred_geometry,
                    },
                    "boundary_masked_chamfer_best_possible_geometry_l2_t0": {
                        "value": chamfer_best_possible,
                    },
                    "boundary_masked_t2p_best_possible_geometry_l2_t0": {
                        "value": t2p_best_possible,
                    },
                    "boundary_masked_p2t_best_possible_geometry_l2_t0": {
                        "value": p2t_best_possible,
                    },
                }
            )

        return batch_metrics

    @torch.no_grad()
    def evaluate(self):
        metrics_sums = {}
        metrics_counts = {}

        for batch in tqdm(self.loader, desc="Evaluating"):
            batch_metrics = self.step(batch)

            self.accumulate(
                metrics_sums,
                metrics_counts,
                batch_metrics,
            )

        global_metrics = self.reduce_metrics(
            metrics_sums,
            metrics_counts,
        )

        for k in sorted(metrics_counts):
            print(f"{k}: {metrics_counts[k].item()} valid samples")

        return global_metrics

    def step(self, batch):
        raise NotImplementedError

    @torch.no_grad()
    def run_viz(
        self, 
        max_samples, 
        laplacian : bool,
        out_dir = Path("out") / "viz",
    ):
        ds_name = self.dataset.ds_path.name
        method_name = self.method_name

        assert isinstance(max_samples, int) and 0 <= max_samples <= len(self.dataset)
        
        saved_samples = 0

        pbar = tqdm(
            total=max_samples,
            desc="Running visualization",
            unit="sample",
        )

        for batch in self.loader:
            step_output = self.step(
                batch,
                return_arrays=True,
            )

            (
                batch_metrics,
                rays,            # (B,Hd,Wd,3)
                img,             # (B,Hd,Wd,3)
                pred_depth_like, # (B,Hd,Wd)
                targ_z_depth,    # (B,Hd,Wd)
                targ_pmap,       # (B,Hd,Wd,3)
                valid,           # (B,Hd,Wd)
            ) = step_output[:7]

            viz_extra_arrays = (
                step_output[7]
                if len(step_output) > 7
                else None
            )

            B,Hd,Wd = valid.shape
            rays_planar = rays / rays[...,2][...,None] # (B,Hd,Wd,3)

            if self.prediction_space == "rel_inv_z_depth":

                eps = torch.finfo(
                    pred_depth_like.dtype
                ).eps

                min_inv_z_depth = (
                    1.0
                    / self.inverse_method_max_depth
                )

                pred_rel_inv_z_depth = pred_depth_like

                targ_inv_z_depth = torch.where(
                    valid,
                    1.0 / targ_z_depth.clamp_min(eps),
                    torch.zeros_like(targ_z_depth),
                )

                scale_shifted_pred_rel_inv_z_depth = optimal_scale_shift_flat_masked(
                    pred_rel_inv_z_depth.flatten(-2),
                    targ_inv_z_depth.flatten(-2),
                    valid.flatten(-2),
                ).reshape(B,Hd,Wd)

                pred_z_depth = (
                    1.0
                    / pred_rel_inv_z_depth.clamp_min(min_inv_z_depth)
                )

                pred_z_depth_scale_shift = (
                    1.0
                    / scale_shifted_pred_rel_inv_z_depth.clamp_min(min_inv_z_depth)
                )

            else:

                pred_z_depth = pred_depth_like

                pred_z_depth_scale_shift = optimal_scale_shift_flat_masked(
                    pred_z_depth.flatten(-2),
                    targ_z_depth.flatten(-2),
                    valid.flatten(-2),
                ).reshape(B,Hd,Wd)

            pmap_pred_geometry = (
                rays_planar * pred_z_depth[...,None]
            )

            pmap_best_possible_given_rel_depth = (
                rays_planar * pred_z_depth_scale_shift[...,None]
            )

            if laplacian:
               
                pred_lplc = order_2(pred_z_depth)    # (B,Hd-2,Wd-2)
                targ_lplc = order_2(targ_z_depth)    # (B,Hd-2,Wd-2)

                valid_lplc = order_2_valid(valid)    # (B,Hd-2,Wd-2)

            pred_viz_z_depth = depth_to_viz(
                pred_z_depth,
                torch.ones_like(
                    valid,
                    dtype=torch.bool,
                ),
            )
            targ_viz_z_depth = depth_to_viz(
                targ_z_depth,
                valid,
            )

            batch_size = pred_z_depth.shape[0]

            for i in range(min(batch_size, max_samples - saved_samples)):

                global_idx = saved_samples

                pred_viz_z_depth_i = pred_viz_z_depth[i]
                targ_viz_z_depth_i = targ_viz_z_depth[i]

                if laplacian:
                    pred_lplc_i    =     pred_lplc[i].cpu().numpy()
                    targ_lplc_i    =     targ_lplc[i].cpu().numpy()
                    valid_lplc_i   =    valid_lplc[i].cpu().numpy()

                sample_out_path = out_dir / ds_name / f"{global_idx:02d}"

                sample_out_path.mkdir(exist_ok=True, parents=True)

                for name, tensor in [
                    ("rays", rays[i]),
                    ("valid", valid[i]),
                    ("pmap_gt", targ_pmap[i]),
                    (
                        f"pmap_pred_geometry_{method_name}",
                        pmap_pred_geometry[i],
                    ),
                    (
                        f"pmap_best_possible_given_rel_depth_{method_name}",
                        pmap_best_possible_given_rel_depth[i],
                    ),
                ]:
                    path = sample_out_path / f"{name}.npz"

                    method_specific = (
                        name == f"pmap_pred_geometry_{method_name}"
                        or name == f"pmap_best_possible_given_rel_depth_{method_name}"
                    )

                    if not method_specific and path.exists():
                        continue

                    np.savez_compressed(
                        path,
                        data=tensor.detach().cpu().numpy(),
                    )

                if viz_extra_arrays is not None:
                    for name, tensor in viz_extra_arrays.items():
                        tensor_i = (
                            tensor[i]
                            if isinstance(tensor, torch.Tensor)
                            else tensor[i]
                        )

                        if name == "pixel_inst":
                            pixel_inst = torch.nn.functional.interpolate(
                                tensor_i[None,None].float(),
                                size=(Hd,Wd),
                                mode="nearest",
                            )[0,0].long().cpu().numpy()

                            colors = np.array(
                                [
                                    [ 31, 119, 180],
                                    [255, 127,  14],
                                    [ 44, 160,  44],
                                ],
                                dtype=np.uint8,
                            )

                            plt.imsave(
                                sample_out_path / f"pixel_inst_{method_name}.png",
                                colors[pixel_inst],
                            )

                            continue

                        if name in ["horiz_pix", "verti_pix"]:
                            conn = tensor_i.float()

                            if name == "horiz_pix":
                                conn = torch.nn.functional.pad(
                                    conn,
                                    (0,1,0,0),
                                    value=1.0,
                                )

                            else:
                                conn = torch.nn.functional.pad(
                                    conn,
                                    (0,0,0,1),
                                    value=1.0,
                                )

                            conn = torch.nn.functional.interpolate(
                                conn[None,None],
                                size=(Hd,Wd),
                                mode="nearest",
                            )[0,0].cpu().numpy()

                            plt.imsave(
                                sample_out_path / f"{name}_{method_name}.png",
                                1.0 - conn,
                                cmap="gray",
                                vmin=0.0,
                                vmax=1.0,
                            )

                            continue

                        np.savez_compressed(
                            sample_out_path / f"{name}_{method_name}.npz",
                            data=(
                                tensor_i.detach().cpu().numpy()
                                if isinstance(tensor_i, torch.Tensor)
                                else np.asarray(tensor_i)
                            ),
                        )

                img_path = sample_out_path / "rgb.png"
                if not img_path.exists():
                    img_i = img[i].cpu().numpy()
                    plt.imsave(img_path, img_i)

                plt.imsave(
                    fname = sample_out_path / f"z_depth_{method_name}.png",
                    arr   = pred_viz_z_depth_i,
                )

                gt_path = sample_out_path / f"z_depth_true.png"
                if not gt_path.exists():
                    plt.imsave(
                        fname = gt_path,
                        arr   = targ_viz_z_depth_i,
                    )

                if laplacian:
                    for tensor, name, is_gt in [
                        (pred_lplc_i, f"z_depth_lplc_{method_name}", False),
                        (targ_lplc_i, f"z_depth_lplc_target", True),
                    ]:
                        path = sample_out_path / (name + ".png")
                        if is_gt and path.exists():
                            continue

                        tensor = np.ma.array(tensor, mask=~valid_lplc_i)

                        if valid_lplc_i.any():
                            v = max(np.percentile(np.abs(tensor.compressed()), 99), 1e-8)
                        else:
                            v = 1.0

                        gamma = 2.0
                        tensor = np.sign(tensor) * (np.abs(tensor) / v) ** gamma

                        cmap = plt.get_cmap("seismic").copy()
                        cmap.set_bad("black")

                        plt.imsave(
                            path,
                            tensor,
                            cmap=cmap,
                            vmin=-1,
                            vmax=1,
                        )

                metrics_i = {
                    k : v["value"][i].item()
                    for k,v in batch_metrics.items()
                }

                metrics_path = sample_out_path / f"metrics_{method_name}.txt"

                with open(metrics_path, "w") as f:
                    for k, v in metrics_i.items():
                        f.write(f"{k}: {v:.6f}\n")

                saved_samples += 1
                pbar.update(1)

            if saved_samples >= max_samples:
                break

        pbar.close()

    @torch.no_grad()
    def evaluate_inference_cost(
        self,
        warmup=10,
        num_samples=100,
        return_times=False,
        metric_alignment=False,
    ):
        assert torch.cuda.is_available()

        iterator = iter(self.loader)

        for _ in range(warmup):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(self.loader)
                batch = next(iterator)

            if metric_alignment:
                inference_output = self.inference_step(
                    batch
                )

                self.alignment_step(
                    inference_output
                )

            else:
                self.inference_step(
                    batch
                )

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        relative_depth_times = []
        metric_alignment_times = []
        times = []

        for _ in range(num_samples):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(self.loader)
                batch = next(iterator)

            if metric_alignment:
                torch.cuda.synchronize()
                start = time.perf_counter()

                inference_output = self.inference_step(
                    batch
                )

                torch.cuda.synchronize()
                inference_end = time.perf_counter()

                self.alignment_step(
                    inference_output
                )

                torch.cuda.synchronize()
                alignment_end = time.perf_counter()

                relative_depth_time = (
                    inference_end - start
                )

                metric_alignment_time = (
                    alignment_end - inference_end
                )

                total_time = (
                    relative_depth_time
                    + metric_alignment_time
                )

            else:
                torch.cuda.synchronize()
                start = time.perf_counter()

                self.inference_step(
                    batch
                )

                torch.cuda.synchronize()
                end = time.perf_counter()

                relative_depth_time = 0.0
                metric_alignment_time = 0.0
                total_time = end - start

            relative_depth_times.append(
                relative_depth_time
            )

            metric_alignment_times.append(
                metric_alignment_time
            )

            times.append(
                total_time
            )

        peak_vram = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        relative_depth_times = np.asarray(
            relative_depth_times
        )

        metric_alignment_times = np.asarray(
            metric_alignment_times
        )

        times = np.asarray(
            times
        )

        result = {
            "relative_depth_mean_ms": (
                relative_depth_times.mean() * 1000
            ),
            "relative_depth_median_ms": (
                np.median(relative_depth_times) * 1000
            ),
            "relative_depth_std_ms": (
                relative_depth_times.std() * 1000
            ),
            "metric_alignment_mean_ms": (
                metric_alignment_times.mean() * 1000
            ),
            "metric_alignment_median_ms": (
                np.median(metric_alignment_times) * 1000
            ),
            "metric_alignment_std_ms": (
                metric_alignment_times.std() * 1000
            ),
            "mean_ms": times.mean() * 1000,
            "median_ms": np.median(times) * 1000,
            "std_ms": times.std() * 1000,
            "fps": 1.0 / np.median(times),
            "peak_vram_gb": peak_vram,
        }

        if return_times:
            return result, {
                "relative_depth": relative_depth_times,
                "metric_alignment": metric_alignment_times,
                "total": times,
            }

        return result
