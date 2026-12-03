**Reproducibility note**. This version of the code has only been tested in our development environment. Before publication, we will test it on other machines and provide complete instructions for installing dependencies, preparing the data, and running the experiments.

**Overview**. This repository contains the scripts used to reproduce the results reported in the project. The instructions below outline the steps required to reproduce the reported results. Some steps require manual dataset downloads and path or configuration setup.

# Installation

Create and activate the provided environment:

```bash
mamba env create -f environment.yml
mamba activate monomaniac
```

## Set Up External Methods

The source code for the external methods used in our experiments is included under `external_repos/`. The only modification to the original implementations is that, for methods using bilinear interpolation in their final upsampling stage, we replace it with nearest-neighbor interpolation. This better preserves depth boundaries and reduces flying-pixel artifacts. We apply this change consistently to avoid favoring methods that already use boundary-preserving upsampling.

Model weights are not included. See [Set Up External Methods](setup_external_methods.md) for instructions on downloading and placing the required pretrained checkpoints.

# Download Datasets

Set `DATA_ROOT` in `data_processing/config.py` to the directory where datasets should be stored.

Download the datasets from their official sources:

- Training:
    - [HyperSim](https://github.com/apple-aiml-research/ml-hypersim).
- Zero-Shot Benchmarks:
    - [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
    - [DIODE](https://diode-dataset.org/)
    - [iBims-1](https://www.asg.ed.tum.de/lmf/ibims1/)
    - [WMGStereo](https://huggingface.co/datasets/lakudiusang/WMGStereo)

Place the downloaded datasets under `<DATA_ROOT>/raw/` using the directory names expected by `data_processing/config.py`:

```text
<DATA_ROOT>/raw/
├── hypersim/
├── DIODE/
├── iBims-1/
├── NYU-Depth-V2/
└── WMGStereo-Indoor/
```

These top-level directory names must match the paths expected by `data_processing/config.py`; keep the internal directory structure of each downloaded dataset unchanged.


# Training

## Process the Training Dataset
```bash
python -m data_processing.format_and_standardize.hypersim
python -m data_processing.process
python -m data_processing.mix_shuffle_shard
```

Official HyperSim train/val splits are mixed into a single training dataset; the official HyperSim test split serves as our validation split during training.

## Reproduce Training

Depending on your available VRAM, you can increase `global_batch_size` in `method/ours_standalone/ours_standalone_config.py` and decrease `accumulation_steps` accordingly: to reproduce our training setup, `global_batch_size * accumulation_steps` should equal 128.

Train the MonoManiac network with:

```bash
python -m method.ours_standalone.ours_train
```

Monitor training using TensorBoard:

```bash
tensorboard --logdir logs
```

Train for 9 epochs. In TensorBoard, open the Scalars tab and disable smoothing. You should reach the following validation metrics for the non-EMA checkpoint.

```text
eval/patch_discontinuity_horiz_IoU > 0.71
eval/patch_discontinuity_verti_IoU > 0.70
eval/patch_inst_delta_1_metric > 0.70
eval/patch_inst_delta_1_scale_shift > 0.97
eval/patch_num_inst_macro_IoU > 0.73
eval/pixel_inst_macro_iou > 0.66
```

The EMA checkpoint should achieve higher validation performance, but we use the non-EMA checkpoint for all reported benchmarks.

Then, set `inference_ckpt_path` in `method/ours_standalone/ours_standalone_config.py` to the path of the corresponding non-EMA checkpoint.

# Benchmarks

## Format the Benchmark Datasets
```bash
python -m data_processing.format.diode.format_diode
python -m data_processing.format.ibims.format_ibims
python -m data_processing.format.nyuv2.format_nyuv2
python -m data_processing.format.wmg_stereo.format_wmg
```

## Reproduce Experiments
```bash
python -m experiments.benchmark_01
python -m experiments.benchmark_02
python -m experiments.benchmark_03
python -m experiments.get_viz_data
```

### Note on PPD
For PPD, we recommend using the original environment provided by the PPD authors. PPD runs substantially slower in our main environment.

For the inference-speed benchmark, we therefore use PPD in its dedicated environment, where it runs substantially faster than in our main environment.

We therefore recommend first running the experiments with PPD disabled. Then, disable the other methods, enable PPD, and rerun the experiments in the dedicated PPD environment.

## Reproduce 3D Visualizations using Experimental Results

```bash
python -m experiments.viz_3D -d out/viz/<ds_name>/<sample_id>
```

## Reproduce Tables and Figures using Experimental Results

```bash
python -m tables.make_table_01
python -m tables.make_table_02
python -m tables.make_table_03
```

```bash
python -m make_depth_and_pcd_views
python -m make_depth_and_pcd_views_suppl_fig
python -m make_ours_predictions_demo_fig
python -m make_fig_suppl_01
python -m make_fig_suppl_02
python -m make_fig_suppl_03
```