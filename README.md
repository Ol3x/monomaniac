### Environment setup

We recommend using [Mamba](https://mamba.readthedocs.io/) to create the environment.

```bash
mamba env create -f environment.yml
mamba activate monomaniac
```

Install PyTorch separately using the command appropriate for your GPU from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

### Quick inference demo + 3D visualization

Download one of the example `.zip` files from the repository's **Releases** page:

- `wmgstereo_example_00.zip`
- `nyuv2_example_00.zip`
- `nyuv2_example_01.zip`
- `nyuv2_example_02.zip`
- `ibims1_example_00.zip`
- `diode_example_00.zip`

Download the required checkpoints and place them in:

- `monomaniac.pt`: [MonoManiac checkpoint](https://huggingface.co/AlexandreOlech/monomaniac)
- `dinov3_vith16plus.pth`: download the official DINOv3 ViT-H+/16 weights from the [DINOv3 repository](https://github.com/facebookresearch/dinov3).

```text
checkpoints/
├── dinov3_vith16plus.pth
└── monomaniac.pt
```

Extract the example archive, then run:

```bash
python -m method.ours_standalone.ours_standalone_infer \
    -s /path/to/example_sample.npz
```

This runs inference and opens the predicted 3D geometry in an interactive Polyscope viewer. Use WASD and the left and right mouse buttons to navigate.

### Reproducing the paper

For full instructions on dataset preparation, training, benchmarks, and reproducing the reported results, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).