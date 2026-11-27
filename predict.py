"""Predict from the command line or import as a module.

Integrated with SQLite database for automated diagnostic logging and treatment retrieval.

Usage:
    python predict.py path/to/leaf.jpg
    python predict.py "data/plantvillage dataset/color/Apple___Apple_scab/00075aa8-d81a-4184-8541-b692b78d398a___FREC_Scab 3335.JPG" --field 1
"""
import sys
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

import config as C
from utils import load_class_names, pretty, get_disease_info, analyze_leaf_lesions, get_multilingual_advice
import database

_model = None
_names = None


def get_model():
    """Load and cache the trained Keras model."""
    global _model
    if _model is None:
        if not C.MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {C.MODEL_PATH}. "
                "Please run 'python train.py' first to train or build the model."
            )
        _model = tf.keras.models.load_model(str(C.MODEL_PATH), compile=False)
    return _model


def get_labels():
    """Load and cache class names."""
    global _names
    if _names is None:
        _names = load_class_names()
    return _names


def predict_image(
    img,
    top_k: int = 3,
    log_to_db: bool = True,
    field_id: int = None,
    notes: str = None,
    image_name: str = None,
):
    """Predict crop disease from an image and optionally log to SQLite database.

    Args:
        img: File path (str or Path) or PIL.Image.Image.
        top_k: Number of top predictions to return.
        log_to_db: If True, saves record to SQLite database.
        field_id: Optional ID of the agricultural field/plot.
        notes: Optional observation remarks.
        image_name: Optional custom filename for audit logging.

    Returns:
        List of tuples: (formatted_label, probability, raw_class_name, info_dict)
    """
    model = get_model()
    names = get_labels()

    if isinstance(img, (str, Path)):
        img_path = Path(img)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        if image_name is None:
            image_name = img_path.name
        img = Image.open(img_path)
    elif image_name is None:
        image_name = "uploaded_leaf.jpg"

    # Convert to RGB and resize to model's expected shape
    img_rgb = img.convert("RGB").resize(C.IMG_SIZE)
    arr = np.expand_dims(np.array(img_rgb, dtype="float32"), axis=0)

    # Note: Model includes Rescaling layer, so raw [0, 255] float32 is expected
    probs = model.predict(arr, verbose=0)[0]

    num_outputs = len(probs)
    num_classes = len(names)

    if num_outputs != num_classes:
        print(
            f"WARNING: Model output dimension ({num_outputs}) differs from labels count ({num_classes}). "
            "Please retrain with 'python train.py'.",
            file=sys.stderr
        )
        if num_outputs < num_classes:
            names = names[:num_outputs]
        else:
            names = names + [f"Class_{i}" for i in range(num_classes, num_outputs)]

    k = min(top_k, len(names), len(probs))
    idx = probs.argsort()[::-1][:k]

    results = []
    for i in idx:
        raw_name = names[i]
        p = float(probs[i])
        formatted = pretty(raw_name)
        info = get_disease_info(raw_name)
        results.append((formatted, p, raw_name, info))

    # Log prediction into SQLite database
    if log_to_db and results:
        try:
            top1_raw = results[0][2]
            top1_conf = results[0][1]
            top2_raw = results[1][2] if len(results) > 1 else None
            top2_conf = results[1][1] if len(results) > 1 else None
            top3_raw = results[2][2] if len(results) > 2 else None
            top3_conf = results[2][1] if len(results) > 2 else None

            pred_id = database.log_prediction(
                predicted_class_key=top1_raw,
                confidence=top1_conf,
                field_id=field_id,
                image_name=image_name,
                top2_class_key=top2_raw,
                top2_confidence=top2_conf,
                top3_class_key=top3_raw,
                top3_confidence=top3_conf,
                notes=notes,
            )
            # Attach database ID to first result's info
            results[0][3]["db_log_id"] = pred_id
        except Exception as e:
            print(f"Warning: Failed to log prediction to SQLite: {e}", file=sys.stderr)

    return results


def main():
    parser = argparse.ArgumentParser(description="Predict crop disease and save to SQLite audit log")
    parser.add_argument("image", help="Path to leaf image file")
    parser.add_argument("--top-k", type=int, default=3, help="Number of predictions to display (default: 3)")
    parser.add_argument("--field", type=int, default=None, help="Field ID to link this prediction with in SQLite")
    parser.add_argument("--notes", type=str, default=None, help="Field notes or comments")
    parser.add_argument("--no-log", action="store_true", help="Skip logging to SQLite database")
    args = parser.parse_args()

    image_path = args.image
    print("\n" + "=" * 68)
    print(f"🌿 Plant & Crop Disease Prediction: {Path(image_path).name}")
    print("=" * 68)

    try:
        predictions = predict_image(
            image_path,
            top_k=args.top_k,
            log_to_db=not args.no_log,
            field_id=args.field,
            notes=args.notes,
        )
    except Exception as e:
        print(f"Error during prediction: {e}", file=sys.stderr)
        sys.exit(1)

    top_formatted, top_conf, top_raw, top_info = predictions[0]
    is_healthy = "healthy" in top_formatted.lower()
    sev_pct, _, stg = analyze_leaf_lesions(image_path, is_healthy=is_healthy)

    print(f"\n🎯 Primary Diagnosis: {top_formatted}")
    print(f"   Confidence:        {top_conf * 100:.2f}%")
    print(f"   Health Status:     {top_info['status']} ({top_info['severity']} severity)")
    print(f"   Infection Severity:{sev_pct:.1f}% leaf surface affected [{stg}]")
    if "pathogen" in top_info:
        print(f"   Pathogen Type:     {top_info['pathogen']}")
    print(f"   Symptoms / Summary:{top_info['summary']}")

    if "db_log_id" in top_info:
        print(f"   🗄️ SQL Audit Log:   Saved to SQLite database [Record ID: #{top_info['db_log_id']}]")

    print("\n📋 Top Predictions:")
    for label, conf, raw, _ in predictions:
        bar = "█" * int(conf * 30)
        print(f"   - {label:42s} {conf * 100:5.1f}%  |{bar}")

    print("\n💡 Recommended Agricultural Action (from SQL Agronomic Database):")
    for step in top_info["recommendations"]:
        print(f"   • {step}")

    # Multilingual Advice
    multi = get_multilingual_advice(top_raw)
    print("\n🌐 Regional Agricultural Advisories:")
    print(f"   • हिंदी:  {multi['hi']['action']}")
    print(f"   • मराठी: {multi['mr']['action']}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
