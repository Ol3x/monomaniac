# augmentations.py

import torch
from torchvision.transforms import functional as TF

def augment_photometric(img: torch.Tensor):
    """
    Args:
        img : (3,H,W), float tensor in [0,1]

    Returns:
        img : (3,H,W), photometrically augmented
    """

    if torch.rand(()) < 0.8:
        brightness = torch.empty(()).uniform_(0.8, 1.2).item()
        img = TF.adjust_brightness(img, brightness)

    if torch.rand(()) < 0.8:
        contrast = torch.empty(()).uniform_(0.8, 1.2).item()
        img = TF.adjust_contrast(img, contrast)

    if torch.rand(()) < 0.8:
        saturation = torch.empty(()).uniform_(0.8, 1.2).item()
        img = TF.adjust_saturation(img, saturation)

    if torch.rand(()) < 0.2:
        sigma = torch.empty(()).uniform_(0.1, 1.0).item()
        img = TF.gaussian_blur(
            img,
            kernel_size=[5,5],
            sigma=[sigma,sigma],
        )

    return img.clamp(0.0, 1.0)

# visualize augmentations
if __name__ == "__main__":
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    from data_processing.config import processed_paths

    ds_path = Path(processed_paths["hypersim"]["train"])
    sample_paths = list(ds_path.rglob("*.npz"))

    n_samples = 30
    rng = np.random.default_rng(42)
    selected = rng.choice(sample_paths, size=n_samples, replace=False)

    fig, axes = plt.subplots(n_samples, 2, figsize=(10, 3 * n_samples))

    for i, path in enumerate(selected):
        with np.load(path) as sample:
            img = torch.as_tensor(sample["img"], dtype=torch.float32)

        augmented = augment_photometric(img.permute(2, 0, 1))
        augmented = augmented.permute(1, 2, 0)

        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Original")

        axes[i, 1].imshow(augmented)
        axes[i, 1].set_title("Augmented")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    plt.show()