# ours_standalone_pipeline.py
import os
import math
import itertools
from pathlib import Path
from tqdm import tqdm

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from dataset.dataset_wds import DatasetBuilder
from network.dinov3_with_rays import DinoV3WithRays
from network.dav3_with_rays import DAV3WithRays
from method.ours_standalone.ours_standalone_network_head import PaINHead
from functional.losses.patch_inst_losses.patch_inst_e_depth_loss import patch_inst_e_depth_loss
from functional.losses.patch_inst_losses.patch_inst_num_inst_loss import patch_inst_num_inst_loss
from functional.losses.patch_inst_losses.patch_inst_connect_loss import patch_inst_connect_loss
from functional.losses.patch_inst_losses.pixel_inst_loss import pixel_inst_loss
from functional.metrics.standard_metrics.metrics import (
    delta_1,
    abs_rel,
)
from functional.metrics.patch_inst_metrics.patch_num_inst_macro_iou import patch_num_inst_macro_IoU
from functional.metrics.patch_inst_metrics.patch_inst_binary_iou import patch_inst_discontinuity_IoU
from functional.metrics.patch_inst_metrics.patch_inst_delta_1 import patch_inst_delta_1
from functional.metrics.patch_inst_metrics.patch_inst_abs_rel import patch_inst_abs_rel
from functional.metrics.patch_inst_metrics.pixel_inst_macro_iou import pixel_inst_macro_iou
from functional.scale_shift_invariance import optimal_scale_shift_flat
from functional.distributed import accumulate

def unwrap_model(model):
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model

class OursStandalonePipeline:
    def __init__(
            self,
            use_ddp : bool,
            train_splits_paths : list[Path],
            eval_splits_paths  : list[Path],
            global_batch_size : int,
            accumulation_steps : int,
            world_size : int,
            num_workers : int,
            prefetch_factor : int,
            use_torch_compile   : bool,
            base_lr : float,
            warmup_steps : int,
            weight_decay : float,
            max_epochs : int,
            Hn : int,
            Wn : int,
            D  : int,
            K  : int,
            P  : int,
            frozen_vit : bool,
            min_e_depth : float,
            max_e_depth : float,
            enable_logging : bool,
            run_log_dir : Path,
            precision : str,
            channels_last : bool,
            backbone : str,
            dino_repo_dir : str,
            dino_ckpt_path : str | None,
            dav3_repo_dir : str,
            dav3_model_dir : str | None,
            ours_ckpt_path : str | None,
            tree_depth : int,
            tree_width : int,
            shard_size : int,
            train_shuffle : bool,
            eval_shuffle : bool,
            use_ema : bool,
            ema_beta : float,
            ema_epoch_start : int,
            ema_epoch_end : int,
            ckpt_to_save : str,
    ):
        self.use_ddp = use_ddp
        self.accumulation_steps = accumulation_steps
        self.max_epochs = max_epochs
        self.Hn = Hn
        self.Wn = Wn
        self.D  = D
        self.K  = K
        self.P  = P
        self.base_lr = base_lr
        self.weight_decay = weight_decay
        self.channels_last = channels_last
        self.enable_logging = enable_logging
        self.run_log_dir = run_log_dir
        self.best_eval_value = float("inf")
        self.best_ckpt_path = None
        assert precision in ["fp16", "bf16"]
        self.precision = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[precision]
        self.frozen_vit = frozen_vit
        self.return_mode = "all"

        self.use_ema = use_ema
        self.ema_beta = ema_beta
        self.ema_epoch_start = ema_epoch_start
        self.ema_epoch_end = ema_epoch_end

        self.ema_head_state = None
        self.ema_backbone_state = None

        if self.use_ema:
            assert 0.0 <= self.ema_beta < 1.0
            assert (
                0
                <= self.ema_epoch_start
                < self.ema_epoch_end
                <= max_epochs
            )

        assert ckpt_to_save in ["best_only", "all"]
        self.ckpt_to_save = ckpt_to_save

        if use_ddp:
            self.local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(self.local_rank)

            if not dist.is_initialized():
                dist.init_process_group(backend="nccl")
        else:
            self.local_rank = 0
        
        self.writer = None
        self.ema_writer = None

        if self.local_rank == 0 and self.enable_logging:
            self.writer = SummaryWriter(
                log_dir=run_log_dir,
            )

            if self.use_ema:
                self.ema_writer = SummaryWriter(
                    log_dir=Path(run_log_dir) / "ema",
                )

        if train_splits_paths:

            train_ds_builder = DatasetBuilder(
                return_mode       = self.return_mode,
                splits_paths      = train_splits_paths,
                global_batch_size = global_batch_size,
                world_size        = world_size,
                num_workers       = num_workers,
                prefetch_factor   = prefetch_factor,
                tree_depth        = tree_depth,
                tree_width        = tree_width,
                shard_size        = shard_size,
                shuffle           = train_shuffle,
                mode              = "train",
            )
            self.train_loader = train_ds_builder.get_loader()

        eval_ds_builder = DatasetBuilder(
            return_mode       = self.return_mode,
            splits_paths      = eval_splits_paths,
            global_batch_size = global_batch_size,
            world_size        = world_size,
            num_workers       = num_workers,
            prefetch_factor   = prefetch_factor,
            tree_depth        = tree_depth,
            tree_width        = tree_width,
            shard_size        = shard_size,
            shuffle           = eval_shuffle,
            mode              = "eval",
        )
        self.eval_loader  =  eval_ds_builder.get_loader()

        if backbone.startswith("dinov3_"):
            self.backbone = DinoV3WithRays(
                dino_repo_dir,
                dino_ckpt_path,
                backbone,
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

        if ours_ckpt_path is not None:
            head_state_dict = torch.load(
                ours_ckpt_path, 
                map_location="cpu",
            )["head"]
            self.head.load_state_dict(head_state_dict)
                

            vit_state_dict = torch.load(
                ours_ckpt_path, 
                map_location="cpu",
            )["vit"]
            self.backbone.load_state_dict(vit_state_dict)
            if self.local_rank == 0:
                print(f"Loaded ckpt from {ours_ckpt_path}")

        if self.frozen_vit:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        if use_ddp:
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.backbone = self.backbone.to(self.device)
        self.head = self.head.to(self.device)

        if channels_last:
            self.backbone = self.backbone.to(memory_format=torch.channels_last)
            self.head = self.head.to(memory_format=torch.channels_last)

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

        if use_ddp:
            self.head = DDP(self.head, device_ids=[self.local_rank])
            if not self.frozen_vit:
                self.backbone = DDP(
                    self.backbone,
                    device_ids=[self.local_rank],
                )

        if self.frozen_vit:
            self.optimizer = torch.optim.AdamW(
                self.head.parameters(),
                lr = self.base_lr,
                weight_decay = self.weight_decay,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                itertools.chain(
                    self.head.parameters(),
                    self.backbone.parameters(),
                ),
                lr = self.base_lr,
                weight_decay = self.weight_decay,
            )
        self.warmup_steps = warmup_steps

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, 
            self._lr_lambda,
        )

        if self.use_ema:
            self.optimizer_steps_per_epoch = math.ceil(
                len(self.train_loader) / self.accumulation_steps
            )

            self.ema_start_step = (
                self.ema_epoch_start
                * self.optimizer_steps_per_epoch
            )

            self.ema_end_step = (
                self.ema_epoch_end
                * self.optimizer_steps_per_epoch
            )

            self.optimizer_step_idx = 0

    @staticmethod
    def init_ddp():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    def _lr_lambda(self, step):
        if step < self.warmup_steps:
            return step / self.warmup_steps

        max_steps = math.ceil(
            len(self.train_loader) / self.accumulation_steps
        ) * self.max_epochs
        progress = (step - self.warmup_steps) / max(1, (max_steps - self.warmup_steps))

        return 0.5 * (1 + math.cos(math.pi * progress))

    def reduce_metrics(self, metrics_sum, total_samples):
        keys = sorted(metrics_sum.keys())

        values = torch.stack([
            metrics_sum[k]
            for k in keys
        ] + [
            torch.tensor(
                total_samples, 
                device=self.device,
                dtype=torch.float32,
            )
        ])

        if self.use_ddp:
            dist.all_reduce(values, op=dist.ReduceOp.SUM)

        reduced = {
            k: (values[i] / values[-1]).item()
            for i, k in enumerate(keys)
        }

        return reduced

    def log_metrics(
            self,
            metrics,
            split,
            step,
            writer=None,
    ):
        if writer is None:
            writer = self.writer

        for name, value in metrics.items():
            writer.add_scalar(
                f"{split}/{name}",
                value,
                step,
            )

    def step(
            self,
            batch,
            split,
            return_preds=False,
    ):
        (
            img,
            ray_dir,
            targ_e_depth,
            _,
            targ_topk_anchor_e_depth,
            targ_num_inst,
            targ_pixel_inst,
            _,
            targ_horiz,
            targ_verti,
        ) = batch

        batch_size = img.size(0)

        img = img.to(self.device, non_blocking=True)

        if self.channels_last:
            img = img.contiguous(memory_format=torch.channels_last)

        ray_dir = ray_dir.to(
            self.device,
            non_blocking=True,
        )

        targ_e_depth = targ_e_depth.to(
            self.device,
            non_blocking=True,
        )

        targ_topk_anchor_e_depth = targ_topk_anchor_e_depth.to(
            self.device, 
            non_blocking=True,
        )

        targ_num_inst = targ_num_inst.to(
            self.device, 
            non_blocking=True,
        )

        targ_horiz = targ_horiz.to(
            self.device, 
            non_blocking=True,
        )

        targ_verti = targ_verti.to(
            self.device, 
            non_blocking=True,
        )

        targ_pixel_inst = targ_pixel_inst.to(
            self.device, 
            non_blocking=True,
        )

        is_train = split == "train"
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.precision,
            enabled=(self.device.type == "cuda"),
        ):
            with torch.set_grad_enabled(is_train and not self.frozen_vit):
                features = self.backbone(
                    img, 
                    ray_dir,
                ) # (B,Np,D)

            with torch.set_grad_enabled(is_train):
                (
                    pred_topk_anchor_e_depth,
                    pred_num_inst_logits, 
                    pred_horiz_logits, 
                    pred_verti_logits, 
                    pred_pixel_inst_logits, 
                ) = self.head(
                    features,
                    return_mode="all",
                )

                losses = {
                    "patch_inst_e_depth_l1_inv": {
                        "value" : patch_inst_e_depth_loss(
                            pred_topk_anchor_e_depth,
                            targ_topk_anchor_e_depth,
                            targ_num_inst,
                            invert_depth=True,
                            scale_invariant=False,
                        ),
                        "weight": 1,
                    },
                    "patch_inst_e_depth_l1_scaled": {
                        "value" : patch_inst_e_depth_loss(
                            pred_topk_anchor_e_depth,
                            targ_topk_anchor_e_depth,
                            targ_num_inst,
                            invert_depth=False,
                            scale_invariant=True,
                        ),
                        "weight": 1,
                    },
                    "patch_num_inst_cross_entropy": {
                        "value" : patch_inst_num_inst_loss(
                            pred_num_inst_logits,
                            targ_num_inst,
                        ),
                        "weight": 1,
                    },
                    "patch_horiz_connect_CE" : {
                        "value" : patch_inst_connect_loss(
                            pred_horiz_logits,
                            targ_horiz,
                            targ_num_inst,                                
                        ),
                        "weight" : 1,
                    },
                    "patch_verti_connect_CE" : {
                        "value" : patch_inst_connect_loss(
                            pred_verti_logits,
                            targ_verti,
                            targ_num_inst,                                
                        ),
                        "weight" : 1,
                    },
                    "pixel_inst_cross_entropy": {
                        "value" : pixel_inst_loss(
                            pred_pixel_inst_logits,
                            targ_pixel_inst,
                        ),
                        "weight": 1,
                    },
                }
                total = sum(
                    loss["weight"]*loss["value"] 
                    for loss in losses.values()
                )
                losses["total"] = {"value" : total}

            if is_train:
                total.sum().backward()

            with torch.no_grad():
                if return_preds:
                    (
                        pred_pmap, 
                        pred_e_depth, 
                        pred_topk_e_depth, 
                        pred_num_inst, 
                        pred_horiz, 
                        pred_verti, 
                        pred_inst,
                    ) = self.head.infer_point_map(
                        features,
                        ray_dir,
                        return_preds=True,
                    )
                    preds = (
                        pred_e_depth,
                        pred_topk_e_depth,
                        pred_num_inst,
                        pred_horiz,
                        pred_verti,
                        pred_inst,
                    )
                                        
                else:
                    pred_pmap = self.head.infer_point_map(
                        features, ray_dir,
                    )

                targ_pmap = (
                    ray_dir * targ_e_depth[:,None,:,:]
                ).permute(
                    0,2,3,1
                )

                pred_z_depth = pred_pmap[...,2].flatten(1)
                targ_z_depth = targ_pmap[...,2].flatten(1)

                scale_shifted_pred_z_depth = optimal_scale_shift_flat(
                    pred_z_depth,
                    targ_z_depth,
                )


                metrics = {
                    "patch_inst_delta_1_metric" : {
                        "value" : patch_inst_delta_1(
                            pred_topk_anchor_e_depth,
                            targ_topk_anchor_e_depth,
                            targ_num_inst,
                            scale_shift_invariant=False,
                        ),
                    },
                    "patch_inst_delta_1_scale_shift" : {
                        "value" : patch_inst_delta_1(
                            pred_topk_anchor_e_depth,
                            targ_topk_anchor_e_depth,
                            targ_num_inst,
                            scale_shift_invariant=True,
                        ),
                    },
                    "patch_inst_abs_rel_metric" : {
                        "value" : patch_inst_abs_rel(
                            pred_topk_anchor_e_depth,
                            targ_topk_anchor_e_depth,
                            targ_num_inst,
                            scale_shift_invariant=False,
                        ),
                    },
                    "patch_inst_abs_rel_scale_shift" : {
                        "value" : patch_inst_abs_rel(
                            pred_topk_anchor_e_depth,
                            targ_topk_anchor_e_depth,
                            targ_num_inst,
                            scale_shift_invariant=True,
                        ),
                    },
                    "patch_num_inst_macro_IoU" : {
                        "value" : patch_num_inst_macro_IoU(
                            pred_num_inst_logits,
                            targ_num_inst,
                        ),
                    },
                    "patch_discontinuity_horiz_IoU" : {
                        "value" : patch_inst_discontinuity_IoU(
                            pred_horiz_logits,
                            targ_horiz,
                            targ_num_inst,
                        ),
                    },
                    "patch_discontinuity_verti_IoU" : {
                        "value" : patch_inst_discontinuity_IoU(
                            pred_verti_logits,
                            targ_verti,
                            targ_num_inst,
                        ),
                    },
                    "pixel_inst_macro_iou": {
                        "value" : pixel_inst_macro_iou(
                            pred_pixel_inst_logits,
                            targ_pixel_inst,
                        ),
                    },
                    "delta_1_metric": {
                        "value" : delta_1(
                            pred_z_depth,
                            targ_z_depth,
                        ),
                    },
                    "abs_rel_metric": {
                        "value" : abs_rel(
                            pred_z_depth,
                            targ_z_depth,
                        ),
                    },
                    "delta_1_scale_shift": {
                        "value" : delta_1(
                            scale_shifted_pred_z_depth,
                            targ_z_depth,
                        ),
                    },
                    "abs_rel_scale_shift": {
                        "value" : abs_rel(
                            scale_shifted_pred_z_depth,
                            targ_z_depth,
                        ),
                    },
                }


                for name, loss in losses.items():
                    metrics[name] = {
                        "value": loss["value"].detach(),
                    }
        if return_preds:
            return metrics, batch_size, preds
        else:
            return metrics, batch_size

    @torch.no_grad()
    def init_ema(self):
        head = unwrap_model(self.head)
        backbone = unwrap_model(self.backbone)

        self.ema_head_state = {
            name: tensor.detach().clone()
            for name, tensor in head.state_dict().items()
        }

        self.ema_backbone_state = {
            name: tensor.detach().clone()
            for name, tensor in backbone.state_dict().items()
        }

    @torch.no_grad()
    def update_ema(self):
        if self.ema_head_state is None:
            self.init_ema()
            return

        head_state = unwrap_model(self.head).state_dict()
        backbone_state = unwrap_model(self.backbone).state_dict()

        for name, tensor in head_state.items():
            ema_tensor = self.ema_head_state[name]

            if ema_tensor.is_floating_point():
                ema_tensor.mul_(self.ema_beta).add_(
                    tensor.detach(),
                    alpha=1.0 - self.ema_beta,
                )
            else:
                ema_tensor.copy_(tensor.detach())

        for name, tensor in backbone_state.items():
            ema_tensor = self.ema_backbone_state[name]

            if ema_tensor.is_floating_point():
                ema_tensor.mul_(self.ema_beta).add_(
                    tensor.detach(),
                    alpha=1.0 - self.ema_beta,
                )
            else:
                ema_tensor.copy_(tensor.detach())

    @torch.no_grad()
    def swap_ema_weights(self):
        assert self.ema_head_state is not None
        assert self.ema_backbone_state is not None

        head_state = unwrap_model(self.head).state_dict()
        backbone_state = unwrap_model(self.backbone).state_dict()

        for name, tensor in head_state.items():
            tmp = tensor.detach().clone()

            tensor.copy_(
                self.ema_head_state[name]
            )

            self.ema_head_state[name].copy_(
                tmp
            )

        for name, tensor in backbone_state.items():
            tmp = tensor.detach().clone()

            tensor.copy_(
                self.ema_backbone_state[name]
            )

            self.ema_backbone_state[name].copy_(
                tmp
            )

    @torch.no_grad()
    def validate_ema(self):
        head_training = self.head.training
        backbone_training = self.backbone.training

        self.swap_ema_weights()

        try:
            ema_eval_metrics = self.validate()

        finally:
            self.swap_ema_weights()

            self.head.train(head_training)
            self.backbone.train(backbone_training)

        return ema_eval_metrics

    def validate(self):
        self.backbone.eval()
        self.head.eval()
        eval_sums = {}
        eval_samples = 0

        val_iter = tqdm(
            self.eval_loader,
            desc=f"Validation",
            disable=self.local_rank != 0,
        )

        for batch in val_iter:
            batch_metrics, batch_size = self.step(batch, "eval")
            accumulate(
                eval_sums, 
                batch_metrics,
            )
            eval_samples += batch_size

        eval_metrics  = self.reduce_metrics(eval_sums, eval_samples)

        return eval_metrics

    def train(self):
        for e in range(self.max_epochs):

            # --- Train ---
            self.head.train()
            if self.frozen_vit:
                self.backbone.eval()
            else:
                self.backbone.train()
            train_sums = {}
            train_samples = 0

            train_iter = tqdm(
                self.train_loader,
                desc=f"Epoch {e+1}/{self.max_epochs}",
                disable=self.local_rank != 0,
            )

            num_train_batches = len(self.train_loader)
            self.optimizer.zero_grad(set_to_none=True)

            ema_updated_this_epoch = False

            for batch_idx, batch in enumerate(train_iter):
                optimizer_step = (
                    (batch_idx + 1) % self.accumulation_steps == 0
                    or batch_idx + 1 == num_train_batches
                )

                batch_metrics, batch_size = self.step(
                    batch,
                    "train",
                )

                if optimizer_step:

                    self.optimizer.step()

                    ema_updated = False

                    if self.use_ema:
                        ema_updated = (
                            self.ema_start_step
                            <= self.optimizer_step_idx
                            < self.ema_end_step
                        )

                        if ema_updated:
                            self.update_ema()
                            ema_updated_this_epoch = True

                        self.optimizer_step_idx += 1

                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)

                accumulate(
                    train_sums, 
                    batch_metrics,
                )
                train_samples += batch_size

            train_metrics = self.reduce_metrics(train_sums, train_samples)

            # --- eval ---
            eval_metrics = self.validate()

            ema_eval_metrics = None

            if (
                self.use_ema and
                self.enable_logging and
                self.ema_head_state is not None and
                self.ema_epoch_start <= e < self.ema_epoch_end
            ):
                ema_eval_metrics = self.validate_ema()


            if self.enable_logging:
                # --- Logging and Ckpt saving (Rank 0 Only) ---
                if self.local_rank == 0:
                    self.log_metrics(
                        train_metrics,
                        "train",
                        e,
                    )
                    self.log_metrics(
                        eval_metrics,
                        "eval",
                        e,
                    )

                    if ema_eval_metrics is not None:
                        self.log_metrics(
                            ema_eval_metrics,
                            "eval",
                            e,
                            writer=self.ema_writer,
                        )
                    
                    # Force TensorBoard to write to disk immediately
                    self.writer.flush()

                    if self.use_ema:
                        self.ema_writer.flush()

                    is_best = eval_metrics["total"] < self.best_eval_value

                    if is_best or (self.ckpt_to_save == "all"):

                        head_to_save = unwrap_model(self.head)
                        backbone_to_save = unwrap_model(self.backbone)

                        ckpt_path = (
                            self.run_log_dir /
                            f"epoch_{e:04d}_eval_loss_{eval_metrics['total']:.4f}.pt"
                        )

                        try:
                            tmp_ckpt_path = ckpt_path.with_suffix(".tmp")


                            torch.save(
                                {
                                    "epoch": e,
                                    "head": head_to_save.state_dict(),
                                    "vit":  backbone_to_save.state_dict(),
                                    "optimizer": self.optimizer.state_dict(),
                                    "scheduler": self.scheduler.state_dict(),
                                    "train_metrics": train_metrics,
                                    "eval_metrics": eval_metrics,
                                },
                                tmp_ckpt_path,
                            )
                            tmp_ckpt_path.rename(ckpt_path)
                            print("saved", ckpt_path)
                        except Exception as ex:
                            print("SAVE FAILED:", repr(ex))
                            
                        if (
                            self.best_ckpt_path is not None and
                            self.best_ckpt_path.exists()    and
                            self.ckpt_to_save == "best_only" 
                        ):
                            self.best_ckpt_path.unlink()
                            
                        self.best_ckpt_path = ckpt_path
                        self.best_eval_value = eval_metrics["total"]

                    # --- EMA checkpoint saving ---
                    if (
                        self.use_ema and
                        self.ema_head_state is not None and
                        ema_updated_this_epoch
                    ):
                        ema_ckpt_path = (
                            self.run_log_dir /
                            f"ema_epoch_{e:04d}_eval_loss_{ema_eval_metrics['total']:.4f}.pt"
                        )

                        try:
                            tmp_ema_ckpt_path = ema_ckpt_path.with_suffix(".tmp")

                            torch.save(
                                {
                                    "epoch": e,
                                    "head": self.ema_head_state,
                                    "vit": self.ema_backbone_state,
                                    "ema_beta": self.ema_beta,
                                    "ema_epoch_start": self.ema_epoch_start,
                                    "ema_epoch_end": self.ema_epoch_end,
                                    "optimizer_step_idx": self.optimizer_step_idx,
                                    "train_metrics": train_metrics,
                                    "eval_metrics": ema_eval_metrics,
                                },
                                tmp_ema_ckpt_path,
                            )

                            tmp_ema_ckpt_path.replace(
                                ema_ckpt_path
                            )

                            print("saved", ema_ckpt_path)

                        except Exception as ex:
                            print("EMA SAVE FAILED:", repr(ex))
                
        # --- Cleanup ---
        if self.enable_logging:
            if self.local_rank == 0:
                self.writer.close()

                if self.use_ema:
                    self.ema_writer.close()

# Smoke test
if __name__ == "__main__":

    import method.ours_standalone.ours_standalone_config as cfg

    pipeline = OursStandalonePipeline(
        use_ddp            = False,
        train_splits_paths = cfg.train_splits_paths,
        eval_splits_paths  = cfg.eval_splits_paths,
        global_batch_size  = cfg.global_batch_size,
        accumulation_steps = cfg.accumulation_steps,
        world_size         = cfg.world_size,
        num_workers        = cfg.num_workers,
        prefetch_factor    = cfg.prefetch_factor,
        use_torch_compile  = False,
        base_lr            = cfg.base_lr,
        warmup_steps       = cfg.warmup_steps,
        weight_decay       = cfg.weight_decay,
        max_epochs         = cfg.max_epochs,
        Hn                 = cfg.Hn,
        Wn                 = cfg.Wn,
        D                  = cfg.D,
        K                  = cfg.K,
        P                  = cfg.P,
        frozen_vit         = cfg.frozen_vit,
        min_e_depth        = cfg.min_e_depth,
        max_e_depth        = cfg.max_e_depth,
        enable_logging     = False,
        run_log_dir        = cfg.run_log_dir,
        precision          = cfg.precision,
        channels_last      = cfg.channels_last,
        backbone           = cfg.backbone,
        dino_repo_dir      = cfg.dino_repo_dir,
        dino_ckpt_path     = cfg.dino_ckpt_path,
        dav3_repo_dir      = cfg.dav3_repo_dir,
        dav3_model_dir     = cfg.dav3_model_dir,
        ours_ckpt_path     = cfg.train_init_ckpt_path,
        tree_depth         = cfg.tree_depth,
        tree_width         = cfg.tree_width,
        shard_size         = cfg.shard_size,
        train_shuffle      = cfg.train_shuffle,
        eval_shuffle       = cfg.eval_shuffle,
        use_ema            = cfg.use_ema,
        ema_beta           = cfg.ema_beta,
        ema_epoch_start    = cfg.ema_epoch_start,
        ema_epoch_end      = cfg.ema_epoch_end,
        ckpt_to_save       = cfg.ckpt_to_save,
    )

    test_validate=False
    if test_validate:
        pipeline.validate()

    test_train=True
    if test_train:
        pipeline.train()