"""
Model definition and Grad-CAM utility.

This mirrors the architecture used in notebooks/chest_xray_training.ipynb exactly,
so weights trained there load cleanly here. Keeping this in one shared module (rather
than copy-pasting into the notebook) is the actual production pattern -- the notebook
is for experimentation, this module is what ships.
"""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    """Build the DenseNet121 classifier. pretrained=False at inference time --
    we always load our own fine-tuned weights, no need to also download ImageNet weights."""
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def load_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    model = build_model(num_classes=len(CLASS_NAMES), pretrained=False)
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at '{checkpoint_path}'. "
            "Train the model with notebooks/chest_xray_training.ipynb first, "
            "or place a trained .pth file at this path."
        )
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


class GradCAM:
    """Grad-CAM explainability for the DenseNet121 model.

    Identical logic to the notebook version -- reused here so the API returns the same
    kind of visual explanation a user already saw validated during training/evaluation.

    Implementation note: we deliberately use a *forward* hook that grabs the activation
    tensor and attaches a tensor-level `.register_hook()` to capture its gradient, rather
    than a module-level `register_full_backward_hook`. DenseNet121's forward pass applies
    an in-place ReLU immediately after this layer, which is incompatible with backward
    hooks on the module itself (PyTorch raises a "view + inplace" autograd error). Hooking
    the tensor directly sidesteps that entirely and is the standard fix for Grad-CAM on
    DenseNet-style architectures.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, input, output):
        self.activations = output
        output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad.detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None):
        """Returns (cam as HxW numpy array in [0,1], predicted class idx, softmax probs)."""
        self.model.eval()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        self.activations = self.activations.detach()
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()
        return cam, class_idx, probs


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """The last batch-norm layer before global pooling in DenseNet121 -- the conventional
    Grad-CAM hook point for this architecture."""
    return model.features.norm5
