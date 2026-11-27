"""Train the plant detection model (transfer learning with MobileNetV2).

Usage:
    python train.py
    python train.py --epochs-head 5 --epochs-fine 5
    python train.py --max-samples 100    # quick training run
"""
import argparse
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import matplotlib.pyplot as plt

import config as C
from utils import load_datasets, save_class_names, pretty


def build_model(num_classes: int):
    """Construct MobileNetV2 transfer-learning model without Lambda layers."""
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.15),
    ], name="augmentation")

    base = MobileNetV2(
        input_shape=C.IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False

    inputs = layers.Input(shape=C.IMG_SIZE + (3,), name="input_image")
    x = augment(inputs)
    # Native Rescaling [-1, 1] matching MobileNetV2 preprocess_input: (x / 127.5) - 1.0
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="preprocess")(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="PlantCropMobileNetV2")
    return model, base


def plot_history(histories, path):
    """Plot and save training and validation metrics."""
    acc = sum([h.history.get("accuracy", []) for h in histories if h is not None], [])
    val = sum([h.history.get("val_accuracy", []) for h in histories if h is not None], [])
    loss = sum([h.history.get("loss", []) for h in histories if h is not None], [])
    vloss = sum([h.history.get("val_loss", []) for h in histories if h is not None], [])

    if not acc:
        return

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(acc, label="Train Acc", color="#2e7d32", lw=2)
    ax[0].plot(val, label="Val Acc", color="#1565c0", lw=2)
    ax[0].set_title("Classification Accuracy")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Accuracy")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend()

    ax[1].plot(loss, label="Train Loss", color="#c62828", lw=2)
    ax[1].plot(vloss, label="Val Loss", color="#ef6c00", lw=2)
    ax[1].set_title("Cross-Entropy Loss")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[1].grid(True, alpha=0.3)
    ax[1].legend()

    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(path), dpi=130)
    plt.close()
    print(f"Saved training plot to {path}")


def main():
    parser = argparse.ArgumentParser(description="Train MobileNetV2 plant disease classifier")
    parser.add_argument("--epochs-head", type=int, default=C.EPOCHS_HEAD, help="Epochs for training head")
    parser.add_argument("--epochs-fine", type=int, default=C.EPOCHS_FINE, help="Epochs for fine-tuning")
    parser.add_argument("--batch-size", type=int, default=C.BATCH_SIZE, help="Batch size")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for quick test")
    args = parser.parse_args()

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    C.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("🌿 Plant & Crop Disease Classifier Training")
    print(f"Data source: {C.DATA_DIR}")
    print("=" * 60)

    train_ds, val_ds, class_names = load_datasets(data_dir=C.DATA_DIR, batch_size=args.batch_size)
    save_class_names(class_names)
    num_classes = len(class_names)
    print(f"Loaded {num_classes} classes successfully.")

    if args.max_batches:
        print(f"Limiting to {args.max_batches} batches per epoch (Fast Mode)...")
        train_ds = train_ds.take(args.max_batches)
        val_ds = val_ds.take(max(2, args.max_batches // 4))

    model, base = build_model(num_classes)
    model_path_str = str(C.MODEL_PATH)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path_str,
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            patience=4,
            restore_best_weights=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.3,
            patience=2,
            monitor="val_loss",
            verbose=1,
        ),
    ]

    histories = []

    # Stage 1: train classifier head
    if args.epochs_head > 0:
        print("\n--- Stage 1: Training Classifier Head (Frozen Backbone) ---")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=C.LR_HEAD),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        h1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs_head,
            callbacks=callbacks,
        )
        histories.append(h1)

    # Stage 2: fine-tune top of backbone
    if args.epochs_fine > 0:
        print("\n--- Stage 2: Fine-Tuning Top Layers of MobileNetV2 ---")
        base.trainable = True
        for layer in base.layers[:C.FINE_TUNE_FROM]:
            layer.trainable = False
        print(f"Unfrozen backbone layers from layer #{C.FINE_TUNE_FROM} upwards.")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=C.LR_FINE),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs_fine,
            callbacks=callbacks,
        )
        histories.append(h2)

    # Save final model
    model.save(model_path_str)
    print(f"\n[DONE] Model successfully saved to {model_path_str}")

    plot_history(histories, C.OUTPUT_DIR / "training_curves.png")


if __name__ == "__main__":
    main()
