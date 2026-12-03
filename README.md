### Environment setup

We recommend using [Mamba](https://mamba.readthedocs.io/) to create the environment.

```bash
mamba env create -f environment.yml
mamba activate monomaniac
```

Install PyTorch separately using the command appropriate for your GPU from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

### Quick inference demo + 3D visualization

Download one of the example `.npz` files from the repository's **Releases** page:

- `wmgstereo_example_00.npz`
- `nyuv2_example_00.npz`
- `nyuv2_example_01.npz`
- `nyuv2_example_02.npz`
- `ibims1_example_00.npz`
- `diode_example_00.npz`

Then run:

```bash
python -m method.ours_standalone.ours_standalone_infer \
    -s /path/to/example_sample.npz
```

This runs inference and opens the predicted 3D geometry in an interactive Polyscope viewer.

### Reproducing the paper

For full instructions on dataset preparation, training, benchmarks, and reproducing the reported results, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).