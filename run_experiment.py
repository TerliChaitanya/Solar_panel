from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models import build_model
from visuals import save_confusion, save_gradcam, save_history

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "multi_class_dataset_chaitanya"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class FolderDataset(Dataset):
    def __init__(self, root: Path, classes: List[str], transform, binary: bool):
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        class_to_index = {name: index for index, name in enumerate(classes)}
        for class_name in classes:
            source_class = class_name
            if binary and class_name == "Faulty":
                source_classes = [name for name in SIX_CLASSES if name != "Clean"]
                if (root / "Fault").is_dir():
                    source_classes = ["Fault"]
            else:
                source_classes = [source_class]
            for source in source_classes:
                folder = root / source
                for path in folder.rglob("*"):
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        self.samples.append((path, class_to_index[class_name]))
        if not self.samples:
            raise FileNotFoundError(f"No images found under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), label, str(path)


SIX_CLASSES = ["Bird-drop", "Clean", "Dusty", "Electrical-damage", "Physical-Damage", "Snow-Covered"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_transforms():
    train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    evaluation = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train, evaluation


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    running_loss, targets, predictions = 0.0, [], []
    for images, labels, _ in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        running_loss += loss.item() * labels.size(0)
        targets.extend(labels.cpu().numpy())
        predictions.extend(logits.argmax(dim=1).detach().cpu().numpy())
    return running_loss / len(loader.dataset), accuracy_score(targets, predictions)


def predict(model, loader, device):
    model.eval()
    targets, predictions, probabilities, paths = [], [], [], []
    with torch.no_grad():
        for images, labels, batch_paths in loader:
            logits = model(images.to(device, non_blocking=True))
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            targets.extend(labels.numpy())
            predictions.extend(np.argmax(probs, axis=1))
            probabilities.extend(probs)
            paths.extend(batch_paths)
    return np.array(targets), np.array(predictions), np.array(probabilities), paths


def freeze_pretrained_backbone(model: nn.Module, model_name: str) -> None:
    if model_name == "unet_encoder":
        return
    if model_name == "hybrid_vit_effnet":
        for branch in (model.vit, model.efficientnet):
            for parameter in branch.parameters():
                parameter.requires_grad = False
        return
    for parameter in model.parameters():
        parameter.requires_grad = False
    classifier = model.get_classifier()
    for parameter in classifier.parameters():
        parameter.requires_grad = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["binary", "multiclass"], required=True)
    parser.add_argument("--model", choices=["vgg16", "resnet50", "xception", "mobilenet", "efficientnet_b0", "unet_encoder", "hybrid_vit_effnet"], required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ["Clean", "Faulty"] if args.task == "binary" else SIX_CLASSES
    train_transform, eval_transform = make_transforms()
    train_data = FolderDataset(args.dataset / "train", classes, train_transform, args.task == "binary")
    val_data = FolderDataset(args.dataset / "val", classes, eval_transform, args.task == "binary")
    test_data = FolderDataset(args.dataset / "test", classes, eval_transform, args.task == "binary")
    loaders = {
        "train": DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda"),
        "val": DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda"),
    }

    model = build_model(args.model, len(classes), pretrained=not args.no_pretrained).to(device)
    freeze_pretrained_backbone(model, args.model)
    counts = np.bincount([label for _, label in train_data.samples], minlength=len(classes))
    weights = torch.tensor(len(train_data) / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=2)

    output_dir = ROOT / "results" / args.task / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best_model.pth"
    history: Dict[str, list] = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val = -1.0
    stale_epochs = 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step(val_accuracy)
        for key, value in [("train_loss", train_loss), ("val_loss", val_loss), ("train_accuracy", train_accuracy), ("val_accuracy", val_accuracy)]:
            history[key].append(float(value))
        print(f"{args.task}/{args.model} epoch {epoch}/{args.epochs}: train_acc={train_accuracy:.4f} val_acc={val_accuracy:.4f}")
        if val_accuracy > best_val:
            best_val = val_accuracy
            stale_epochs = 0
            torch.save({"model": model.state_dict(), "classes": classes, "task": args.task, "model_name": args.model}, best_path)
        else:
            stale_epochs += 1
            if stale_epochs >= 4:
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    y_true, y_pred, probabilities, image_paths = predict(model, loaders["test"], device)
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    metrics = {
        "task": args.task,
        "model": args.model,
        "device": str(device),
        "train_images": len(train_data),
        "validation_images": len(val_data),
        "test_images": len(test_data),
        "best_validation_accuracy": best_val,
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "test_recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "test_f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "training_seconds": time.time() - start,
        "classification_report": report,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    save_history(history, output_dir)
    save_confusion(y_true, y_pred, classes, output_dir)
    sample_path = Path(image_paths[int(np.argmax(probabilities.max(axis=1)))])
    save_gradcam(model, sample_path, eval_transform, classes, device, output_dir / "gradcam_sample.png")
    print(json.dumps({key: value for key, value in metrics.items() if not isinstance(value, dict)}, indent=2))


if __name__ == "__main__":
    main()
