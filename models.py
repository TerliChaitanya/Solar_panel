from __future__ import annotations

import torch
import torch.nn as nn
import timm


TRANSFER_MODELS = {
    "vgg16": "vgg16",
    "resnet50": "resnet50",
    "xception": "xception",
    "mobilenet": "mobilenetv3_large_100",
    "efficientnet_b0": "efficientnet_b0",
}


class UNetEncoderClassifier(nn.Module):
    """U-Net-inspired encoder classifier; segmentation needs pixel masks and is separate."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(inputs))


def _replace_classifier(model: nn.Module, num_classes: int) -> nn.Module:
    if hasattr(model, "classifier"):
        classifier = model.classifier
        if isinstance(classifier, nn.Linear):
            model.classifier = nn.Linear(classifier.in_features, num_classes)
        elif isinstance(classifier, nn.Sequential):
            for index in range(len(classifier) - 1, -1, -1):
                if isinstance(classifier[index], nn.Linear):
                    classifier[index] = nn.Linear(classifier[index].in_features, num_classes)
                    break
    elif hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported classifier head for {type(model).__name__}")
    return model


def build_transfer_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name not in TRANSFER_MODELS:
        raise ValueError(f"Unknown transfer model: {name}. Choose from {sorted(TRANSFER_MODELS)}")
    model = timm.create_model(TRANSFER_MODELS[name], pretrained=pretrained, num_classes=num_classes)
    return model


class HybridViTEfficientNet(nn.Module):
    """Feature-level fusion of ViT-B/16 global context and EfficientNet-B3 texture features."""

    def __init__(self, num_classes: int, pretrained: bool = True, projection_dim: int = 512):
        super().__init__()
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=pretrained, num_classes=0)
        self.efficientnet = timm.create_model("efficientnet_b3", pretrained=pretrained, num_classes=0)
        self.vit_projection = nn.Sequential(nn.Linear(self.vit.num_features, projection_dim), nn.LayerNorm(projection_dim), nn.GELU())
        self.efficientnet_projection = nn.Sequential(nn.Linear(self.efficientnet.num_features, projection_dim), nn.LayerNorm(projection_dim), nn.GELU())
        self.classifier = nn.Sequential(
            nn.Linear(projection_dim * 2, 512),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        vit_features = self.vit_projection(self.vit(inputs))
        efficientnet_features = self.efficientnet_projection(self.efficientnet(inputs))
        return self.classifier(torch.cat([vit_features, efficientnet_features], dim=1))


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "unet_encoder":
        return UNetEncoderClassifier(num_classes)
    if name == "hybrid_vit_effnet":
        return HybridViTEfficientNet(num_classes, pretrained=pretrained)
    return build_transfer_model(name, num_classes, pretrained=pretrained)
