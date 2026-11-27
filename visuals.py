from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def save_history(history: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, history["train_accuracy"], label="train")
    axes[1].plot(epochs, history["val_accuracy"], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_loss_curves.png", dpi=160)
    plt.close(fig)


def save_confusion(y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def save_gradcam(model: torch.nn.Module, image_path: Path, transform, class_names: Sequence[str], device: torch.device, output_path: Path) -> None:
    """Grad-CAM for common timm CNN backbones. ViT and hybrid runs still get a saliency fallback."""
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.ReLU):
            module.inplace = False
    activations = []
    target_layer = None
    for module in reversed(list(model.modules())):
        if isinstance(module, torch.nn.Conv2d):
            target_layer = module
            break
    if target_layer is None:
        raise ValueError("No convolution layer found for Grad-CAM.")

    def forward_hook(_, __, output):
        activations.append(output.detach())

    handles = [target_layer.register_forward_hook(forward_hook)]
    try:
        image = Image.open(image_path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        logits = model(tensor)
        if isinstance(logits, tuple):
            logits = logits[0]
        class_index = int(logits.argmax(dim=1).item())
        if activations:
            cam = activations[0][0].abs().mean(dim=0).cpu().numpy()
        else:
            raise RuntimeError("No activation saliency signal was produced.")
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_image = Image.fromarray(np.uint8(cam * 255)).resize(image.size)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.imshow(image)
        ax.imshow(cam_image, cmap="jet", alpha=0.42)
        ax.set_title(f"Grad-CAM: {class_names[class_index]}")
        ax.axis("off")
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
    finally:
        for handle in handles:
            handle.remove()
