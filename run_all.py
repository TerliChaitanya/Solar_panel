from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = ["vgg16", "resnet50", "xception", "mobilenet", "efficientnet_b0", "unet_encoder", "hybrid_vit_effnet"]


def main():
    parser = argparse.ArgumentParser(description="Run the complete transfer-learning comparison matrix.")
    parser.add_argument("--task", choices=["binary", "multiclass"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    records = []
    for model_name in MODELS:
        command = [
            sys.executable,
            str(ROOT / "run_experiment.py"),
            "--task", args.task,
            "--model", model_name,
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--workers", str(args.workers),
        ]
        if args.no_pretrained:
            command.append("--no-pretrained")
        result = subprocess.run(command, cwd=ROOT, check=False)
        metrics_path = ROOT / "results" / args.task / model_name / "metrics.json"
        if result.returncode == 0 and metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            records.append({
                "model": model_name,
                "task": args.task,
                "device": metrics["device"],
                "best_validation_accuracy": metrics["best_validation_accuracy"],
                "test_accuracy": metrics["test_accuracy"],
                "test_precision_macro": metrics["test_precision_macro"],
                "test_recall_macro": metrics["test_recall_macro"],
                "test_f1_macro": metrics["test_f1_macro"],
                "training_seconds": metrics["training_seconds"],
            })
        else:
            print(f"Experiment failed: {model_name}")

    comparison = pd.DataFrame(records).sort_values("test_f1_macro", ascending=False)
    output = ROOT / "results" / args.task
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "comparison.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
