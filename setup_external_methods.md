# Setup External Methods

The source code for the external methods used in our experiments is included under `external_repos/`. Model weights are not included and must be downloaded separately from the corresponding official sources.

## MoGe 2

Download the **MoGe-2 ViT-L** checkpoint from the [official MoGe model release](https://huggingface.co/Ruicheng/moge-2-vitl-normal). Save it as:

```text
checkpoints/moge2.pt
```

## DINOv3

The pretrained **DINOv3 ViT-H+/16** checkpoint is required only to reproduce MonoManiac training. It is not required for standalone or enhancer inference with the released `monomaniac.pt` checkpoint.

For training, obtain access to the pretrained DINOv3 weights by following the instructions in the [official DINOv3 repository](https://github.com/facebookresearch/dinov3).

After downloading the ViT-H+/16 checkpoint, place it at:

```text
checkpoints/dinov3_vith16plus.pth
```

If a different DINOv3 backbone is selected in `method/ours_standalone/ours_standalone_config.py`, download the corresponding checkpoint and place it under `checkpoints/` using the filename specified in that configuration.

## Depth Anything V2

Download the **Depth Anything V2 Large (ViT-L)** checkpoint from the [official Depth Anything V2 model release](https://huggingface.co/depth-anything/Depth-Anything-V2-Large) and place it at:

```text
checkpoints/depth_anything_v2_vitl.pth
```

## Depth Pro

Download the pretrained Depth Pro checkpoint using the script provided by the authors, from the project root:

```bash
source external_repos/ml-depth-pro/get_pretrained_models.sh
```

This downloads the checkpoint to `checkpoints/depth_pro.pt`.

## Depth Anything 3

Download **DA3-LARGE-1.1** from the [official Depth Anything 3 model release](https://huggingface.co/depth-anything/DA3-LARGE-1.1) and place the model files under:

`external_repos/Depth-Anything-3/checkpoints/DA3-LARGE-1.1/`

## MDA

Download the MDA checkpoints from the [official MDA model release](https://huggingface.co/sy000/MDA). Our experiments use `DA3_MOG_Sky_LogL2.ckpt`.

The MDA code expects the checkpoint at:

```text
external_repos/MDA/checkpoints/MDA/DA3_MOG_Sky_LogL2.ckpt
```

## Pixel-Perfect-Depth

Download the MoGe-2-based Pixel-Perfect-Depth checkpoint from the [official model release](https://drive.google.com/file/d/1tabmcsbRVDKDfmO4KU1vOjurzN-wp0HV/view?usp=sharing) and save it as:

```text
checkpoints/ppd_with_moge2.pt
```

Pixel-Perfect-Depth additionally uses the MoGe-2 checkpoint, which is downloaded in the MoGe-2 setup above.