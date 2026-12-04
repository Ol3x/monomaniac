# MonoManiac

Official implementation of **MonoManiac**, a monocular metric depth estimation method designed to produce flying-pixel-free estimations without compromising surface smoothness.

MonoManiac can be used either as a standalone monocular depth estimator or as an enhancer for the predictions of an existing monocular depth regressor.

**Paper:** [arXiv](ARXIV_URL)
**Project page:** [MonoManiac](PROJECT_PAGE_URL)

### Installation & Environment setup

Clone the repository with its submodules:

```bash
git clone --recursive https://github.com/Ol3x/monomaniac.git
cd monomaniac
```

We recommend using [Mamba](https://mamba.readthedocs.io/) to create the environment.

```bash
mamba env create -f environment.yml
mamba activate monomaniac
```

Install PyTorch separately using the command appropriate for your GPU from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

The code was tested with Python 3.13 and PyTorch 2.12. The remaining dependencies and their versions are specified in `environment.yml`.

For the inference demos, we recommend a CUDA GPU with at least 10 GB of VRAM for MonoManiac-Standalone and 12 GB for the MoGe2-based MonoManiac-Enhancer, including the visualization GUI.

For metric 3D point map prediction in a typical inference setting, such as `experiments/benchmark_03.py`, we recommend at least 4 GB of VRAM for MonoManiac-Standalone and 6 GB for MonoManiac-Enhancer. Additional VRAM and runtime details are reported in Table 3 of the paper.

### External repositories

MonoManiac relies on several external repositories included as Git submodules. If you cloned the repository without `--recursive`, initialize them with:

```bash
git submodule update --init --recursive
```

The paths to these repositories are defined in:

```text
external_repos/repo_paths.py
```

### Quick inference demo + 3D visualization

#### MonoManiac-Standalone Demo

Download the required checkpoints:

- `monomaniac.pt`: [MonoManiac checkpoint](https://huggingface.co/AlexandreOlech/monomaniac)
- `dinov3_vith16plus.pth`: download the official DINOv3 ViT-H+/16 weights from the [DINOv3 repository](https://github.com/facebookresearch/dinov3).

Place them in:

```text
checkpoints/
├── dinov3_vith16plus.pth
└── monomaniac.pt
```

Download one of the example `.zip` files from the repository's **Releases** page:

- `wmgstereo_example_00.zip`
- `nyuv2_example_00.zip`
- `nyuv2_example_01.zip`
- `nyuv2_example_02.zip`
- `ibims1_example_00.zip`
- `diode_example_00.zip`

Extract the example archive into:

```text
release_examples/
```

For example:

```text
release_examples/
└── diode_example_00.npz
```

Then run one of:

```bash
python -m method.ours_standalone.ours_standalone_infer \
    -s release_examples/wmgstereo_example_00.npz

python -m method.ours_standalone.ours_standalone_infer \
    -s release_examples/nyuv2_example_00.npz

python -m method.ours_standalone.ours_standalone_infer \
    -s release_examples/nyuv2_example_01.npz

python -m method.ours_standalone.ours_standalone_infer \
    -s release_examples/nyuv2_example_02.npz

python -m method.ours_standalone.ours_standalone_infer \
    -s release_examples/ibims1_example_00.npz

python -m method.ours_standalone.ours_standalone_infer \
    -s release_examples/diode_example_00.npz
```

This runs inference and first displays the RGB image together with the predicted depth, pixel instances, and horizontal/vertical connectivity maps. After closing the 2D visualization window, the predicted point map, mesh, and graph are opened in an interactive Polyscope viewer.

Use WASD and the left and right mouse buttons to navigate in Polyscope.

#### MonoManiac-Enhancer Demo

The MonoManiac enhancer can improve the predictions of any monocular depth regressor at occlusion boundaries, thereby considerably reducing flying pixels. We present a demo with MoGe-2.

For the MoGe-2 enhancer demo, download the official MoGe-2 ViT-L checkpoint with normal prediction from [Hugging Face](https://huggingface.co/Ruicheng/moge-2-vitl-normal), save it as `moge2.pt`, and place it in:

```text
checkpoints/
├── dinov3_vith16plus.pth
├── moge2.pt
└── monomaniac.pt
```

Then run one of:

```bash
python -m method.ours_enhancer.ours_enhancer_infer \
    -s release_examples/wmgstereo_example_00.npz \
    -r moge2

python -m method.ours_enhancer.ours_enhancer_infer \
    -s release_examples/nyuv2_example_00.npz \
    -r moge2

python -m method.ours_enhancer.ours_enhancer_infer \
    -s release_examples/nyuv2_example_01.npz \
    -r moge2

python -m method.ours_enhancer.ours_enhancer_infer \
    -s release_examples/nyuv2_example_02.npz \
    -r moge2

python -m method.ours_enhancer.ours_enhancer_infer \
    -s release_examples/ibims1_example_00.npz \
    -r moge2

python -m method.ours_enhancer.ours_enhancer_infer \
    -s release_examples/diode_example_00.npz \
    -r moge2
```

The enhancer demo uses the same 2D and interactive 3D visualization interface as the standalone model.

### Reproducing the paper

For full instructions on dataset preparation, training, benchmarks, and reproducing the reported results, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

### Citation

If you find MonoManiac useful in your research, please cite:

```bibtex
TODO
```

### Acknowledgments

MonoManiac uses [DINOv3](https://github.com/facebookresearch/dinov3) as its image backbone.

The enhancer framework is designed to operate on the predictions of monocular depth regressors. The repository includes integrations and evaluation scripts for [MoGe-2](https://github.com/microsoft/MoGe), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), and [Depth Pro](https://github.com/apple/ml-depth-pro).

We thank the authors of these projects for making their code and models publicly available. Please refer to the respective repositories for their licenses and terms of use.

### License

This project is released under the [MIT License](LICENSE).

Copyright (c) 2026 Alexandre Olech, Mines Paris - PSL.