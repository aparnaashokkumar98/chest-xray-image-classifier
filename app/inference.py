"""
Inference-time preprocessing. Must exactly match eval_transforms from the training
notebook -- any mismatch here silently degrades model accuracy in production, which is
one of the most common (and hardest to spot) bugs in deployed ML systems.
"""
import base64
import io

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from app.model import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

_transform = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert("RGB")
    return img


def preprocess(img: Image.Image, device: torch.device) -> torch.Tensor:
    tensor = _transform(img).unsqueeze(0)  # add batch dim
    return tensor.to(device)


def denormalize_for_display(img: Image.Image) -> np.ndarray:
    """Resize the *original* image (not the normalized tensor) to IMG_SIZE for overlaying
    the Grad-CAM heatmap in a way that looks natural to a human reviewer."""
    resized = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(resized).astype(np.float32) / 255.0


def overlay_heatmap(base_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Overlay a Grad-CAM heatmap (HxW, values in [0,1]) onto a base RGB image (HxWx3, [0,1])
    using a simple jet-like colormap, without pulling in matplotlib as a runtime dependency."""
    heat = _apply_jet_colormap(cam)
    blended = (1 - alpha) * base_rgb + alpha * heat
    return np.clip(blended, 0, 1)


def _apply_jet_colormap(gray: np.ndarray) -> np.ndarray:
    """Minimal jet colormap approximation: blue (low) -> green -> red (high)."""
    r = np.clip(1.5 - np.abs(4 * gray - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * gray - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * gray - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def array_to_base64_png(arr: np.ndarray) -> str:
    """arr: HxWx3 float in [0,1] -> base64-encoded PNG string for embedding in a JSON API response."""
    img = Image.fromarray((arr * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
