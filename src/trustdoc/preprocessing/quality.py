from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

DegradationMode = Literal["blur", "gaussian_noise", "downscale"]


def load_grayscale_image(source: Path | str | Image.Image | np.ndarray) -> np.ndarray:
    """Load an image path, PIL image, or array as a 2D uint8 grayscale array."""
    if isinstance(source, (str, Path)):
        with Image.open(source) as img:
            return np.asarray(img.convert("L"), dtype=np.uint8)

    if isinstance(source, Image.Image):
        return np.asarray(source.convert("L"), dtype=np.uint8)

    arr = np.asarray(source)
    if arr.ndim == 2:
        return arr.astype(np.uint8, copy=False)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0].astype(np.uint8, copy=False)
        return cv2.cvtColor(arr.astype(np.uint8, copy=False), cv2.COLOR_RGB2GRAY)

    raise ValueError(f"Unsupported image array shape: {arr.shape}")


def compute_image_quality(
    source: Path | str | Image.Image | np.ndarray,
) -> dict[str, float | int]:
    """Compute sharpness, brightness, contrast, and foreground ink ratio."""
    gray = load_grayscale_image(source)
    if gray.size == 0:
        raise ValueError("Empty image")

    height, width = gray.shape
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_intensity = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    # Otsu threshold separates foreground ink (<= threshold) from bright paper background.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    foreground_ratio = float(np.mean(binary == 0))

    return {
        "width": int(width),
        "height": int(height),
        "laplacian_variance": max(laplacian_var, 0.0),
        "mean_intensity": float(np.clip(mean_intensity, 0.0, 255.0)),
        "contrast_std": max(contrast_std, 0.0),
        "foreground_ratio": float(np.clip(foreground_ratio, 0.0, 1.0)),
    }


def apply_synthetic_degradation(
    image: np.ndarray,
    mode: DegradationMode,
    severity: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Apply deterministic synthetic document degradation for robustness evaluation."""
    if severity <= 0.0:
        raise ValueError("severity must be positive")

    arr = np.asarray(image, dtype=np.uint8)
    if mode == "blur":
        ksize = int(2 * round(severity * 2) + 1)
        ksize = max(3, ksize)
        return cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=severity * 1.5)

    if mode == "gaussian_noise":
        rng = np.random.default_rng(seed)
        noise = rng.normal(loc=0.0, scale=severity * 25.0, size=arr.shape)
        noisy = np.clip(arr.astype(np.float32) + noise, 0.0, 255.0)
        return noisy.astype(np.uint8)

    if mode == "downscale":
        scale = max(0.15, min(0.95, 1.0 / (1.0 + severity)))
        height, width = arr.shape[:2]
        small_w = max(16, int(width * scale))
        small_h = max(16, int(height * scale))
        down = cv2.resize(arr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        return cv2.resize(down, (width, height), interpolation=cv2.INTER_LINEAR)

    raise ValueError(f"Unsupported degradation mode: {mode}")
