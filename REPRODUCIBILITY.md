**Reproducibility note**. The instructions below describe the setup used to reproduce the training, benchmarks, tables, figures, and visualizations reported in the paper. Reproducing the full experimental pipeline requires manually downloading datasets and pretrained model checkpoints, and configuring local dataset paths.

**Overview**. This repository contains the scripts used to reproduce the results reported in the paper.

# Installation

Clone the repository with its submodules:

```bash
git clone --recursive https://github.com/Ol3x/monomaniac.git
cd monomaniac
```

Create and activate the provided environment:

```bash
mamba env create -f environment.yml
mamba activate monomaniac
```

Install PyTorch separately using the command appropriate for your GPU from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

The code was tested with Python 3.13 and PyTorch 2.12.

## Set Up External Methods

The source code for the external methods used in our experiments is included under `external_repos/`. The only modification to the original implementations is that, for methods using bilinear interpolation in their final upsampling stage, we replace it with nearest-neighbor interpolation. This better preserves depth boundaries and reduces flying-pixel artifacts. We apply this change consistently to avoid favoring methods that already use boundary-preserving upsampling.

Model weights are not included. See [Set Up External Methods](setup_external_methods.md) for instructions on downloading and placing the required pretrained checkpoints.

# Download Datasets

Download the datasets from their official sources:

- Training:
    - [HyperSim](https://github.com/apple-aiml-research/ml-hypersim).
- Zero-Shot Benchmarks:
    - [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
    - [DIODE](https://diode-dataset.org/)
    - [iBims-1](https://www.asg.ed.tum.de/lmf/ibims1/)
    - [WMGStereo](https://huggingface.co/datasets/lakudiusang/WMGStereo)

Then configure the corresponding `raw`, `std`, `fmt`, and processed dataset paths in `data_processing/config.py` for your local setup. Keep the internal directory structure of each downloaded dataset unchanged.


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

Train for up to 20 epochs. In TensorBoard, open the Scalars tab and disable smoothing. Validation performance typically peaks around epoch 9; use the corresponding non-EMA checkpoint for reproducing the reported results. You should reach the following validation metrics around this point.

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

The benchmark scripts define the methods to run directly in their corresponding `method_to_benchmark` or `methods` dictionaries. Enable or disable methods there as needed before running each experiment.

```bash
python -m experiments.benchmark_01
python -m experiments.benchmark_02
python -m experiments.benchmark_03
python -m experiments.get_viz_data
```

### Note on PPD

We recommend running PPD in the original environment provided by the PPD authors, as it runs substantially slower in our main environment.

For the inference-speed benchmark, first run the experiments with PPD disabled. Then, disable the other methods, enable PPD, and rerun the benchmark in the dedicated PPD environment.

## Reproduce 3D Visualizations using Experimental Results

```bash
python -m experiments.viz_3D -d out/viz/<ds_name>/<sample_id>
```

## Reproduce Tables and Figures using Experimental Results

```bash
python -m paper_visuals.tables.make_table_01
python -m paper_visuals.tables.make_table_02
python -m paper_visuals.tables.make_table_03
```

```bash
python -m paper_visuals.figures.make_depth_and_pcd_views_fig
python -m paper_visuals.figures.make_depth_and_pcd_views_suppl_fig
python -m paper_visuals.figures.make_ours_predictions_demo_fig
python -m paper_visuals.figures.make_fig_suppl_01
python -m paper_visuals.figures.make_fig_suppl_02
python -m paper_visuals.figures.make_fig_suppl_03
```