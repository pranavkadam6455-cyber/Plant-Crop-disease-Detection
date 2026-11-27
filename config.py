"""Central configuration for the plant detection project."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def resolve_data_dir() -> Path:
    """Find the directory containing the per-class image folders.
    
    Checks common extraction layouts:
      1. data/plantvillage dataset/color
      2. data/color
      3. data/PlantVillage
      4. data/
    """
    candidates = [
        BASE_DIR / "data" / "plantvillage dataset" / "color",
        BASE_DIR / "data" / "color",
        BASE_DIR / "data" / "PlantVillage",
        BASE_DIR / "data",
    ]
    for p in candidates:
        if p.exists() and p.is_dir():
            subdirs = [d for d in p.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if len(subdirs) > 1:
                return p
    return BASE_DIR / "data"


DATA_DIR = resolve_data_dir()
MODEL_PATH = BASE_DIR / "models" / "plant_model.keras"
LABELS_PATH = BASE_DIR / "models" / "class_names.json"
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = BASE_DIR / "plant_crop.db"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
VAL_SPLIT = 0.2
SEED = 42

EPOCHS_HEAD = 5        # train only the new classifier head
EPOCHS_FINE = 10       # then fine-tune top layers of the backbone
LR_HEAD = 1e-3
LR_FINE = 1e-5
FINE_TUNE_FROM = 100   # unfreeze MobileNetV2 layers from this index
