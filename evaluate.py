"""Evaluate the trained model: classification report + confusion matrix.

Usage:
    python evaluate.py
    python evaluate.py --max-batches 20   # quick evaluation run
"""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import config as C
from utils import load_datasets, pretty


def main():
    parser = argparse.ArgumentParser(description="Evaluate plant crop detection model")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit number of validation batches")
    args = parser.parse_args()

    print("=" * 60)
    print("📊 Evaluating Plant Crop Detection Model")
    print(f"Model: {C.MODEL_PATH}")
    print("=" * 60)

    if not C.MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {C.MODEL_PATH}. Train a model first with python train.py")

    _, val_ds, class_names = load_datasets(data_dir=C.DATA_DIR)
    model = tf.keras.models.load_model(str(C.MODEL_PATH), compile=False)

    model_classes = model.output_shape[-1]
    if model_classes != len(class_names):
        print(
            f"WARNING: Model was trained for {model_classes} classes, but dataset has {len(class_names)} classes.\n"
            "Please retrain the model with 'python train.py' to match the current dataset structure."
        )

    if args.max_batches:
        print(f"Evaluating on first {args.max_batches} batches...")
        val_ds = val_ds.take(args.max_batches)

    y_true, y_pred = [], []
    batch_idx = 0
    for x, y in val_ds:
        preds = model.predict(x, verbose=0)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())
        batch_idx += 1
        if batch_idx % 20 == 0:
            print(f"  Processed {batch_idx} batches ({len(y_true)} samples)...")

    print(f"\nCompleted inference on {len(y_true)} validation images.\n")

    unique_labels = sorted(list(set(y_true + y_pred)))
    target_names = [pretty(class_names[i]) if i < len(class_names) else f"Class_{i}" for i in unique_labels]

    report = classification_report(
        y_true,
        y_pred,
        labels=unique_labels,
        target_names=target_names,
        digits=3,
        zero_division=0,
    )
    print(report)

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_file = C.OUTPUT_DIR / "evaluation_report.txt"
    report_file.write_text(report, encoding="utf-8")
    print(f"Saved evaluation report to {report_file}")

    # Generate Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
    size = max(10, len(unique_labels) * 0.45)
    plt.figure(figsize=(size, size * 0.85))

    sns.heatmap(
        cm,
        annot=len(unique_labels) <= 15,
        fmt="d",
        cmap="Greens",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=True,
    )
    plt.title("Confusion Matrix - Crop & Disease Classification", fontsize=14, pad=12)
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("Actual True Class", fontsize=11)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    cm_path = C.OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(str(cm_path), dpi=130)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")


if __name__ == "__main__":
    main()
