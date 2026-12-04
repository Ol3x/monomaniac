### Environment setup

We recommend using [Mamba](https://mamba.readthedocs.io/) to create the environment.

```bash
mamba env create -f environment.yml
mamba activate monomaniac
```

Install PyTorch separately using the command appropriate for your GPU from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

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

Extract the example archive, then run one of:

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

This runs inference and opens the predicted 3D geometry in an interactive Polyscope viewer. Use WASD and the left and right mouse buttons to navigate.

#### MonoManiac-Enhancer Demo

The MonoManiac enhancer can improve the predictions of any monocular depth regressor at occlusion boundaries, thereby considerably reducing flying pixels. We present a demo with MoGe2.

For the MoGe2 enhancer demo, download the official MoGe-2 ViT-L checkpoint from [Hugging Face](https://huggingface.co/Ruicheng/moge-2-vitl), save it as `moge2.pt`, and place it in:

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