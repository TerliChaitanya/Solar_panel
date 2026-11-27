from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import transforms

from models import build_model
from run_experiment import FolderDataset, set_seed
from visuals import save_confusion, save_gradcam, save_history

ROOT = Path(__file__).resolve().parent
CLASSES = ["Clean", "Faulty"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def make_transforms():
    train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    evaluation = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evaluation


def set_trainable_head(model: nn.Module, enabled: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.get_classifier().parameters():
        parameter.requires_grad = enabled


def set_trainable_last_blocks(model: nn.Module, block_count: int = 2) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    feature_layers = list(model.features.children())
    layers_per_vgg_block = 7
    for layer in feature_layers[-(layers_per_vgg_block * block_count):]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for parameter in model.get_classifier().parameters():
        parameter.requires_grad = True


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, targets, predictions = 0.0, [], []
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        loss_sum += loss.item() * labels.size(0)
        targets.extend(labels.detach().cpu().numpy())
        predictions.extend(logits.argmax(dim=1).detach().cpu().numpy())
    return loss_sum / len(loader.dataset), accuracy_score(targets, predictions)


def predict_probabilities(model, loader, device):
    model.eval()
    targets, probabilities, paths = [], [], []
    with torch.no_grad():
        for images, labels, batch_paths in loader:
            logits = model(images.to(device, non_blocking=True))
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            targets.extend(labels.numpy())
            paths.extend(batch_paths)
    return np.asarray(targets), np.asarray(probabilities), paths


def choose_threshold(targets, probabilities):
    candidates = np.linspace(0.10, 0.90, 81)
    scores = [balanced_accuracy_score(targets, probabilities >= threshold) for threshold in candidates]
    best_index = int(np.argmax(scores))
    return float(candidates[best_index]), float(scores[best_index])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "binary_dataset")
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform, eval_transform = make_transforms()
    train_data = FolderDataset(args.dataset / "train", CLASSES, train_transform, binary=True)
    val_data = FolderDataset(args.dataset / "val", CLASSES, eval_transform, binary=True)
    test_data = FolderDataset(args.dataset / "test", CLASSES, eval_transform, binary=True)
    loaders = {
        "train": DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda"),
        "val": DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda"),
    }

    model = build_model("vgg16", 2, pretrained=True).to(device)
    counts = np.bincount([label for _, label in train_data.samples], minlength=2)
    weights = torch.tensor(len(train_data) / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    output_dir = ROOT / "results" / "binary" / "vgg16_finetuned"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pth"
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val = -1.0
    start = time.time()

    set_trainable_head(model, True)
    head_optimizer = torch.optim.AdamW(filter(lambda parameter: parameter.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, args.head_epochs + 1):
        train_loss, train_accuracy = run_epoch(model, loaders["train"], criterion, device, head_optimizer)
        val_loss, val_accuracy = run_epoch(model, loaders["val"], criterion, device)
        for key, value in [("train_loss", train_loss), ("val_loss", val_loss), ("train_accuracy", train_accuracy), ("val_accuracy", val_accuracy)]:
            history[key].append(float(value))
        print(f"head epoch {epoch}/{args.head_epochs}: train_acc={train_accuracy:.4f} val_acc={val_accuracy:.4f}")
        if val_accuracy > best_val:
            best_val = val_accuracy
            torch.save(model.state_dict(), checkpoint_path)

    set_trainable_last_blocks(model, block_count=2)
    fine_optimizer = torch.optim.AdamW(filter(lambda parameter: parameter.requires_grad, model.parameters()), lr=1e-5, weight_decay=1e-4)
    for offset in range(args.fine_tune_epochs):
        epoch = args.head_epochs + offset + 1
        train_loss, train_accuracy = run_epoch(model, loaders["train"], criterion, device, fine_optimizer)
        val_loss, val_accuracy = run_epoch(model, loaders["val"], criterion, device)
        for key, value in [("train_loss", train_loss), ("val_loss", val_loss), ("train_accuracy", train_accuracy), ("val_accuracy", val_accuracy)]:
            history[key].append(float(value))
        print(f"fine-tune epoch {epoch}/{args.head_epochs + args.fine_tune_epochs}: train_acc={train_accuracy:.4f} val_acc={val_accuracy:.4f}")
        if val_accuracy > best_val:
            best_val = val_accuracy
            torch.save(model.state_dict(), checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    val_targets, val_probabilities, _ = predict_probabilities(model, loaders["val"], device)
    threshold, validation_balanced_accuracy = choose_threshold(val_targets, val_probabilities)
    test_targets, test_probabilities, image_paths = predict_probabilities(model, loaders["test"], device)
    test_predictions = (test_probabilities >= threshold).astype(int)
    report = classification_report(test_targets, test_predictions, target_names=CLASSES, output_dict=True, zero_division=0)
    metrics = {
        "task": "binary",
        "model": "vgg16_finetuned",
        "device": str(device),
        "head_epochs": args.head_epochs,
        "fine_tune_epochs": args.fine_tune_epochs,
        "train_images": len(train_data),
        "validation_images": len(val_data),
        "test_images": len(test_data),
        "best_validation_accuracy": best_val,
        "validation_balanced_accuracy_at_threshold": validation_balanced_accuracy,
        "selected_fault_threshold": threshold,
        "test_accuracy": accuracy_score(test_targets, test_predictions),
        "test_balanced_accuracy": balanced_accuracy_score(test_targets, test_predictions),
        "test_precision_macro": precision_score(test_targets, test_predictions, average="macro", zero_division=0),
        "test_recall_macro": recall_score(test_targets, test_predictions, average="macro", zero_division=0),
        "test_f1_macro": f1_score(test_targets, test_predictions, average="macro", zero_division=0),
        "training_seconds": time.time() - start,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(test_targets, test_predictions).tolist(),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    save_history(history, output_dir)
    save_confusion(test_targets, test_predictions, CLASSES, output_dir)
    sample_path = Path(image_paths[int(np.argmax(test_probabilities))])
    save_gradcam(model, sample_path, eval_transform, CLASSES, device, output_dir / "gradcam_sample.png")
    print(json.dumps({key: value for key, value in metrics.items() if not isinstance(value, dict)}, indent=2))


if __name__ == "__main__":
    main()
