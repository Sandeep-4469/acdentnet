from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMG_SIZE = 512

ImageInput = Union[str, Path, np.ndarray, Image.Image]

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_image(source: ImageInput) -> Tuple[np.ndarray, int, int]:
    """Load any image source into a resized RGB numpy array (IMG_SIZE × IMG_SIZE).

    Returns:
        img_rgb: (IMG_SIZE, IMG_SIZE, 3) uint8 RGB array.
        orig_w:  original width in pixels.
        orig_h:  original height in pixels.
    """
    if isinstance(source, (str, Path)):
        path = str(source)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")
        bgr = cv2.imread(path)
        if bgr is None:
            raise ValueError(f"Could not decode image: {path}")
        orig_h, orig_w = bgr.shape[:2]
        resized = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE))
        img_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    elif isinstance(source, Image.Image):
        arr = np.array(source.convert("RGB"))
        orig_h, orig_w = arr.shape[:2]
        resized = cv2.resize(arr, (IMG_SIZE, IMG_SIZE))
        img_rgb = resized
    elif isinstance(source, np.ndarray):
        if source.ndim == 2:
            source = cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
        elif source.shape[2] == 4:
            source = cv2.cvtColor(source, cv2.COLOR_RGBA2RGB)
        orig_h, orig_w = source.shape[:2]
        resized = cv2.resize(source, (IMG_SIZE, IMG_SIZE))
        # assume RGB if from PIL/gradio, BGR if from cv2
        img_rgb = resized
    else:
        raise TypeError(f"Unsupported image type: {type(source)}")

    return img_rgb, orig_w, orig_h


def to_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    """Normalize an RGB uint8 image to a model-ready (1, 3, H, W) tensor."""
    return _TRANSFORM(img_rgb).unsqueeze(0)


def to_pil(img_rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(img_rgb)
