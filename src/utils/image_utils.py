"""Small tensor <-> numpy/PIL conversion helpers shared by inference,
evaluation visualization, and the Streamlit app.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def load_image_as_tensor(path: str, image_size: int) -> torch.Tensor:
    """Loads an image and returns a [3, H, W] float tensor in [0, 1] --
    matching what CASIADataset produces (no normalization; the model
    normalizes the RGB branch internally, see src/models/tru_mvss.py).
    """
    import torchvision.transforms.functional as TF

    image = Image.open(path).convert("RGB")
    image = image.resize((image_size, image_size), Image.BILINEAR)
    return TF.to_tensor(image)


def tensor_to_uint8_image(tensor: torch.Tensor) -> np.ndarray:
    """[3, H, W] float tensor in [0, 1] -> [H, W, 3] uint8 numpy array."""
    array = tensor.detach().cpu().clamp(0, 1).numpy()
    array = np.transpose(array, (1, 2, 0))
    return (array * 255).astype(np.uint8)


def mask_tensor_to_uint8(mask: torch.Tensor) -> np.ndarray:
    """[H, W] float tensor (probabilities or binary) -> [H, W] uint8 in [0, 255]."""
    array = mask.detach().cpu().clamp(0, 1).numpy()
    return (array * 255).astype(np.uint8)
