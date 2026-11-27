import json
import re
from pathlib import Path
import tensorflow as tf
from config import DATA_DIR, IMG_SIZE, BATCH_SIZE, VAL_SPLIT, SEED, LABELS_PATH


def discover_classes(data_dir=DATA_DIR):
    """Scan data directory for class subfolders containing images."""
    p = Path(data_dir)
    if not p.exists() or not p.is_dir():
        return []
    classes = [
        d.name for d in p.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ]
    return sorted(classes)


def load_datasets(data_dir=DATA_DIR, batch_size=BATCH_SIZE, img_size=IMG_SIZE):
    """Return (train_ds, val_ds, class_names) from data/<class_name>/*.jpg"""
    p = Path(data_dir)
    if not p.exists() or not any(p.iterdir()):
        raise SystemExit(f"No data found in {data_dir}. See README for dataset setup.")

    classes = discover_classes(p)
    if len(classes) <= 1:
        raise SystemExit(
            f"Expected multiple class folders in {data_dir}, but found {len(classes)} ({classes}). "
            f"Please ensure images are stored in {data_dir}/<class_name>/*.jpg"
        )

    common = dict(
        directory=str(p),
        validation_split=VAL_SPLIT,
        seed=SEED,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="int",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", shuffle=False, **common)
    class_names = train_ds.class_names

    AUTOTUNE = tf.data.AUTOTUNE
    return train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE), class_names


def save_class_names(names, path=LABELS_PATH):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(names, indent=2), encoding="utf-8")


def load_class_names(path=LABELS_PATH):
    p = Path(path)
    if p.exists():
        try:
            names = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(names, list) and len(names) > 1:
                return names
        except Exception:
            pass

    # Self-healing fallback: inspect DATA_DIR
    classes = discover_classes(DATA_DIR)
    if classes and len(classes) > 1:
        save_class_names(classes, p)
        return classes

    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def pretty(label: str) -> str:
    """Format 'Tomato___Late_blight' into 'Tomato - Late Blight'."""
    if not label:
        return ""
    # Remove trailing/leading underscores
    cleaned = label.strip("_")
    # Replace triple underscores with separator
    if "___" in cleaned:
        crop, condition = cleaned.split("___", 1)
    else:
        parts = cleaned.split("__", 1)
        if len(parts) == 2:
            crop, condition = parts
        else:
            crop, condition = cleaned, ""

    crop_clean = crop.replace("_", " ").strip().title()
    if not condition:
        return crop_clean

    cond_clean = condition.replace("_", " ").strip().title()
    # Fix common abbreviations
    cond_clean = re.sub(r"\bTwo Spotted\b", "Two-Spotted", cond_clean, flags=re.IGNORECASE)
    return f"{crop_clean} - {cond_clean}"


def get_disease_info(label: str) -> dict:
    """Return diagnostic details and recommended cultural/chemical treatments.
    Queries the SQLite agronomic database first; falls back to heuristic rules if needed.
    """
    try:
        import database
        db_record = database.get_disease_by_key(label)
        if db_record:
            is_healthy = bool(db_record.get("is_healthy", 0))
            recs = []
            if db_record.get("chemical_treatment"):
                recs.append(f"Chemical Control: {db_record['chemical_treatment']}")
            if db_record.get("organic_treatment"):
                recs.append(f"Organic / Biological: {db_record['organic_treatment']}")
            if db_record.get("prevention"):
                recs.append(f"Cultural Prevention: {db_record['prevention']}")

            severity = db_record.get("severity", "Moderate")
            color_map = {"Severe": "red", "High": "red", "Moderate": "orange", "None": "green"}
            return {
                "status": "Healthy" if is_healthy else f"Diseased ({db_record.get('disease_name')})",
                "severity": severity,
                "color": color_map.get(severity, "blue"),
                "summary": db_record.get("symptoms") or f"Identified {db_record.get('disease_name')}.",
                "pathogen": db_record.get("pathogen_type", "Unknown"),
                "chemical_treatment": db_record.get("chemical_treatment", ""),
                "organic_treatment": db_record.get("organic_treatment", ""),
                "prevention": db_record.get("prevention", ""),
                "recommendations": recs,
            }
    except Exception:
        pass

    formatted = pretty(label)
    label_lower = label.lower()

    if "healthy" in label_lower:
        return {
            "status": "Healthy",
            "severity": "None",
            "color": "green",
            "summary": "Plant foliage appears vibrant, uniform, and free from pathogenic lesions.",
            "recommendations": [
                "Maintain regular drip irrigation and balanced N-P-K nutrient schedules.",
                "Inspect lower leaves weekly for early signs of mites, aphids, or fungal spores.",
                "Ensure adequate plant spacing to allow optimal air circulation and sunlight penetration.",
            ],
        }

    # Common disease pattern matches
    if "blight" in label_lower:
        is_late = "late" in label_lower
        return {
            "status": "Diseased (Blight)",
            "severity": "High" if is_late else "Moderate",
            "color": "red" if is_late else "orange",
            "summary": "Fungal/oomycete blight causing dark water-soaked necrotic lesions on leaves and stems.",
            "recommendations": [
                "Remove and destroy severely infected plant debris immediately; do not compost.",
                "Apply copper-based fungicide or Mancozeb/Chlorothalonil during early onset.",
                "Avoid overhead sprinkler watering to keep leaves dry; water at root base in the morning.",
            ],
        }

    if "scab" in label_lower:
        return {
            "status": "Diseased (Scab)",
            "severity": "Moderate",
            "color": "orange",
            "summary": "Venturia inaequalis fungal infection resulting in olive-green to dark velvety leaf spots.",
            "recommendations": [
                "Apply systemic fungicides (e.g. Myclobutanil or Difenoconazole) during early vegetative stages.",
                "Rake and destroy fallen leaves in autumn to eliminate overwintering fungal spores.",
                "Prune the tree canopy to enhance air movement and rapid drying after rain.",
            ],
        }

    if "rot" in label_lower:
        return {
            "status": "Diseased (Rot)",
            "severity": "High",
            "color": "red",
            "summary": "Fungal rot causing brown to black circular decay, shriveling, or mummification.",
            "recommendations": [
                "Prune out infected twigs and cankers with sterilized shears (70% alcohol).",
                "Apply preventative bio-fungicides or captan/thiophanate-methyl sprays as buds break.",
                "Ensure proper field drainage to avoid root hypoxia and soil fungal proliferation.",
            ],
        }

    if "rust" in label_lower:
        return {
            "status": "Diseased (Rust)",
            "severity": "Moderate",
            "color": "orange",
            "summary": "Puccinia fungal infection producing bright orange, yellow, or reddish-brown pustules.",
            "recommendations": [
                "Apply sulfur-based or azoxystrobin fungicides at the first sign of pustules.",
                "Eradicate nearby alternative host weeds (such as cedar trees or wild grasses).",
                "Plant resistant crop hybrids and rotate crops annually.",
            ],
        }

    if "mildew" in label_lower:
        return {
            "status": "Diseased (Powdery Mildew)",
            "severity": "Moderate",
            "color": "orange",
            "summary": "White or grayish talcum-like powdery fungal growth covering the leaf surface.",
            "recommendations": [
                "Spray neem oil, potassium bicarbonate, or sulfur fungicide solution weekly.",
                "Increase plant spacing and thin dense canopies for maximum sunlight and ventilation.",
                "Avoid excessive nitrogen fertilizer which stimulates lush, vulnerable new growth.",
            ],
        }

    if "virus" in label_lower or "curl" in label_lower or "mosaic" in label_lower:
        return {
            "status": "Diseased (Viral Infection)",
            "severity": "Severe",
            "color": "red",
            "summary": "Plant viral infection causing leaf stunting, curling, yellow mosaic mottling, and reduced yield.",
            "recommendations": [
                "Control vector insect populations (whiteflies, thrips, aphids) using yellow sticky traps and imidacloprid.",
                "Immediately remove and burn infected plants to prevent transmission to adjacent crops.",
                "Disinfect agricultural tools with 10% bleach solution between plant rows.",
            ],
        }

    if "spider" in label_lower or "mite" in label_lower:
        return {
            "status": "Pest Infestation (Spider Mites)",
            "severity": "Moderate",
            "color": "orange",
            "summary": "Tetranychus urticae mites causing yellow speckled stippling and fine webbing under leaves.",
            "recommendations": [
                "Apply insecticidal soap, abamectin, or neem oil, targeting the leaf undersides thoroughly.",
                "Release beneficial predatory insects (e.g., Phytoseiulus persimilis).",
                "Maintain overhead humidity and avoid dusty field conditions that favor mite outbreaks.",
            ],
        }

    if "bacterial" in label_lower or "spot" in label_lower:
        return {
            "status": "Diseased (Bacterial / Fungal Spot)",
            "severity": "Moderate",
            "color": "orange",
            "summary": "Pathogenic spots with yellow chlorotic halos, progressing to shot-hole tissue drop.",
            "recommendations": [
                "Apply fixed copper bactericide combined with mancozeb at 7-10 day intervals during wet weather.",
                "Use certified disease-free seeds and avoid working in wet plant fields.",
                "Rotate with non-solanaceous crops for at least 2 seasons.",
            ],
        }

    # Default fallback
    return {
        "status": "Diagnosed Condition",
        "severity": "Moderate",
        "color": "blue",
        "summary": f"Detected symptoms characteristic of {formatted}.",
        "recommendations": [
            "Monitor plant closely for symptom progression or spreading to neighboring foliage.",
            "Isolate affected specimens or prune diseased sections to prevent spore dispersal.",
            "Consult a regional agriculture extension specialist or plant pathologist with sample photos.",
        ],
    }


def analyze_leaf_lesions(img, is_healthy: bool = False):
    """Estimate percentage of leaf surface affected by lesions and generate visual heatmap overlay."""
    import numpy as np
    from PIL import Image

    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img_rgb = img.convert("RGB")
    arr = np.array(img_rgb, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = (r + g + b) / 3.0

    # Separate foreground leaf blade from background
    leaf_mask = (brightness > 25) & (brightness < 240)
    total_leaf = max(int(np.sum(leaf_mask)), 1)

    if is_healthy:
        severity = 0.0
        overlay = img_rgb.copy()
        stage = "Optimal Foliage Health (Zero Lesions)"
    else:
        exg = 2 * g - r - b
        # Necrotic lesion detection
        diseased_mask = leaf_mask & ((exg < 18) | (r > g * 0.92))
        diseased_pixels = int(np.sum(diseased_mask))
        severity = min(round((diseased_pixels / total_leaf) * 100, 1), 99.0)

        overlay_arr = np.array(img_rgb).copy()
        # Highlight necrotic lesion tissue with distinct warning amber/red overlay
        overlay_arr[diseased_mask, 0] = np.clip(overlay_arr[diseased_mask, 0] * 0.35 + 215, 0, 255)
        overlay_arr[diseased_mask, 1] = np.clip(overlay_arr[diseased_mask, 1] * 0.35 + 45, 0, 255)
        overlay_arr[diseased_mask, 2] = np.clip(overlay_arr[diseased_mask, 2] * 0.35 + 20, 0, 255)
        overlay = Image.fromarray(overlay_arr.astype(np.uint8))

        if severity < 15:
            stage = "Stage 1: Early Lesion Inception (Mild)"
        elif severity < 40:
            stage = "Stage 2: Active Foliar Blight (Moderate)"
        else:
            stage = "Stage 3: Advanced Canopy Necrosis (Severe)"

    return severity, overlay, stage


def get_multilingual_advice(label: str) -> dict:
    """Return agricultural advisory in English, Hindi, and Marathi."""
    label_lower = label.lower()

    if "healthy" in label_lower:
        return {
            "en": {
                "name": "Healthy Foliage",
                "status": "No disease symptoms detected. Foliage is vigorous.",
                "action": "Continue balanced N-P-K fertigation and preventive neem oil sprays every 15 days.",
            },
            "hi": {
                "name": "स्वस्थ फसल (Healthy Crop)",
                "status": "पौधे की पत्तियां पूरी तरह स्वस्थ और हरी-भरी हैं।",
                "action": "संतुलित सिंचाई और 15 दिनों में एक बार नीम तेल का निवारक छिड़काव जारी रखें।",
            },
            "mr": {
                "name": "निरोगी पीक (Healthy Crop)",
                "status": "पाने पूर्णपणे निरोगी व टवटवीत असून रोगाचा कोणताही प्रादुर्भाव नाही.",
                "action": "नियमित ठिबक सिंचन चालू ठेवा व प्रतिबंधात्मक उपाय म्हणून १५ दिवसांतून एकदा निंबोळी अर्क फवारावा.",
            },
        }

    if "blight" in label_lower:
        return {
            "en": {
                "name": "Blight Infection (करपा / झुलसा)",
                "status": "Dark water-soaked necrotic lesions spreading rapidly across foliage.",
                "action": "Apply Mancozeb 75% WP @ 2.5g/L or Cymoxanil + Mancozeb @ 2g/L. Destroy severely infected lower leaves.",
            },
            "hi": {
                "name": "झुलसा रोग (Blight)",
                "status": "पत्तियों पर भूरे-काले पानीदार धब्बे और किनारों का झुलसना।",
                "action": "मैंकोजेब 75% WP @ 2.5 ग्राम प्रति लीटर या साइमोक्सानिल का छिड़काव करें। संक्रमित पत्तियों को तुरंत हटाएं।",
            },
            "mr": {
                "name": "करपा रोग (Leaf Blight)",
                "status": "पानांवर तांबूस-काळे ओलसर डाग पडून पाने जळाल्यासारखी दिसतात.",
                "action": "मॅन्कोझेब ७५% WP (२.५ ग्रॅम/लिटर) किंवा कॉपर ऑक्सिक्लोराईड (३ ग्रॅम/लिटर) ची फवारणी करावी. बाधित पाने तोडून नष्ट करा.",
            },
        }

    if "scab" in label_lower:
        return {
            "en": {
                "name": "Scab Disease (खपली रोग)",
                "status": "Velvety olive-brown spots causing leaf distortion and premature leaf drop.",
                "action": "Spray Myclobutanil 10% WP or Captan 50% WP @ 2.5g/L. Rake fallen foliage.",
            },
            "hi": {
                "name": "स्कैब / खपली रोग (Scab)",
                "status": "पत्तियों पर जैतून जैसे गहरे धब्बे और विकृति।",
                "action": "माइक्लोब्यूटानिल या कैप्टन का छिड़काव करें। बगीचे से गिरी हुई पत्तियों को साफ करें।",
            },
            "mr": {
                "name": "खपली रोग (Scab Disease)",
                "status": "पानांवर काळपट हिरवे व मखमली डाग पडतात, पाने आकसतात.",
                "action": "मायक्लोब्युटॅनिल किंवा कॅप्टन (२.५ ग्रॅम/लिटर) ची फवारणी करावी. झाडाखाली पडलेली पाने गोळा करून जाळून टाकावी.",
            },
        }

    if "rot" in label_lower:
        return {
            "en": {
                "name": "Rot / Fruit Decay (सडन रोग / कूज)",
                "status": "Circular concentric brown to black decay with necrotic tissue breakdown.",
                "action": "Apply Thiophanate-methyl 70% WP @ 1g/L or Carbendazim @ 1g/L. Ensure good drainage.",
            },
            "hi": {
                "name": "सड़न रोग (Rot Disease)",
                "status": "पत्तियों और तनों पर गोलाकार काले-भूरे सड़न वाले धब्बे।",
                "action": "थियोफैनिट-मिथाइल या कार्बेन्डाजिम का छिड़काव करें। खेत में जलभराव न होने दें।",
            },
            "mr": {
                "name": "कूज / सड रोग (Rot Disease)",
                "status": "पाने व देठांवर काळे-तपकिरी सडलेले डाग पडतात.",
                "action": "थायोफॅनेट मिथाईल (१ ग्रॅम/लिटर) किंवा कॉपर हायड्रॉक्साईडची फवारणी करावी. पाण्याचा निचरा योग्य ठेवावा.",
            },
        }

    if "rust" in label_lower:
        return {
            "en": {
                "name": "Rust Infection (तांबेरा / गेरुआ)",
                "status": "Reddish-orange or golden powdery pustules bursting on leaf undersides.",
                "action": "Spray Propiconazole 25% EC @ 1ml/L or Wettable Sulfur 80% WP @ 3g/L immediately.",
            },
            "hi": {
                "name": "गेरुआ / रस्ट रोग (Rust)",
                "status": "पत्तियों पर चमकीले नारंगी-भूरे रंग के फफोले और पाउडर निकलना।",
                "action": "प्रोपिकोनाज़ोल 25% EC (1 मिली/लीटर) या घुलनशील सल्फर (3 ग्राम/लीटर) का छिड़काव करें।",
            },
            "mr": {
                "name": "तांबेरा रोग (Rust Disease)",
                "status": "पानांच्या खालील भागावर नारंगी-तांबूस रंगाचे पुरळ व पावडर तयार होते.",
                "action": "प्रोपिकोनाझोल २५% EC (१ मिली/लिटर) किंवा विद्राव्य गंधक (३ ग्रॅम/लिटर) फवारावे. प्रादुर्भाव वाढू देऊ नये.",
            },
        }

    if "mildew" in label_lower:
        return {
            "en": {
                "name": "Powdery Mildew (भुरी रोग)",
                "status": "White powdery fungal talc covering leaf upper surface.",
                "action": "Spray Dinocap or Wettable Sulfur @ 2.5g/L or Potassium Bicarbonate @ 4g/L.",
            },
            "hi": {
                "name": "चूर्णिल आसिता / भुरी (Powdery Mildew)",
                "status": "पत्तियों की सतह पर सफेद पाउडर जैसा फफूंद जम जाना।",
                "action": "सल्फर 80% WP (2.5 ग्राम/लीटर) या हेक्साकोनाज़ोल (1 मिली/लीटर) का छिड़काव करें।",
            },
            "mr": {
                "name": "भुरी रोग (Powdery Mildew)",
                "status": "पानांच्या वरच्या बाजूवर पांढरी भुकटी/पावडर साचल्यासारखी दिसते.",
                "action": "विद्राव्य गंधक (२.५ ग्रॅम/लिटर) किंवा हेक्झाकोनाझोल (१ मिली/लिटर) ची फवारणी करावी. पिकात हवा खेळती ठेवावी.",
            },
        }

    if "virus" in label_lower or "curl" in label_lower or "mosaic" in label_lower:
        return {
            "en": {
                "name": "Viral Stunt / Leaf Curl (पर्णगुच्छ / चुरडा-मुरडा)",
                "status": "Severe leaf cupping, curling, mosaic mottling transmitted by whiteflies/thrips.",
                "action": "Control whiteflies using Imidacloprid 17.8% SL @ 0.5ml/L + Yellow sticky traps. Uproot infected plants.",
            },
            "hi": {
                "name": "पत्ती मरोड़ / मोज़ेक वायरस (Leaf Curl Virus)",
                "status": "पत्तियां मुड़कर नाव के आकार की हो जाती हैं, विकास रुक जाता है।",
                "action": "सफेद मक्खी नियंत्रण हेतु इमिडाक्लोप्रिड (0.5 मिली/लीटर) छिड़कें। पीले चिपचिपे ट्रैप लगाएं।",
            },
            "mr": {
                "name": "चुरडा-मुरडा / बोकड्या रोग (Leaf Curl Virus)",
                "status": "पाने वरच्या बाजूला आकसतात, आकाराने लहान होतात व पिकाची वाढ खुंटते.",
                "action": "पांढऱ्या माशीच्या नियंत्रणासाठी इमिडाक्लोप्रिड (०.५ मिली/लिटर) फवारावे. पिवळे चिकट सापळे लावावेत व बाधित झाडे उपटून नष्ट करावीत.",
            },
        }

    # Default fallback
    return {
        "en": {
            "name": pretty(label),
            "status": "Pathological symptoms identified on foliage.",
            "action": "Isolate affected crops, maintain foliage dryness, and consult local agriculture extension specialist.",
        },
        "hi": {
            "name": pretty(label),
            "status": "पत्तियों पर रोग के लक्षण पाए गए हैं।",
            "action": "प्रभावित पौधों को अलग करें और क्षेत्रीय कृषि अधिकारी से सलाह लें।",
        },
        "mr": {
            "name": pretty(label),
            "status": "पानांवर रोगाची लक्षणे आढळली आहेत.",
            "action": "बाधित झाडांची निगराणी ठेवावी व स्थानिक कृषी तज्ज्ञांचा सल्ला घ्यावा.",
        },
    }

