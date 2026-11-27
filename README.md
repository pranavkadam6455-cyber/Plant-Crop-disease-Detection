# 🌿 AgroScan AI - Plant & Crop Disease Detection & SQL Management System

An enterprise-ready agricultural intelligence system combining **Deep Learning (Python + MobileNetV2)** with a **Relational SQL Database (SQLite)** and an interactive **Streamlit Dashboard**.

---

## 🏗️ System Architecture

```text
                  +----------------------------------------------+
                  |           User Interface Layer               |
                  |  Streamlit Web Dashboard  |  CLI Scripts     |
                  +----------------------+-----------------------+
                                         |
                     +-------------------+-------------------+
                     |                                       |
                     v                                       v
      +-----------------------------+         +-----------------------------+
      |      Computer Vision        |         |     Relational Database     |
      |   MobileNetV2 CNN Model     |         |     SQLite (plant_crop.db)  |
      | - 38 Crop Disease Classes   |         | - diseases (Knowledge Base) |
      | - Data Augmentation         |         | - predictions (Audit Logs)  |
      | - Transfer Learning Head    |         | - fields (Farm Plots)       |
      | - Real-time Leaf Inference  |         | - treatments_applied        |
      | - Lesion Heatmap & Severity |         |                             |
      +--------------+--------------+         +--------------+--------------+
                     |                                       |
                     +-------------------+-------------------+
                                         |
                                         v
                  +----------------------------------------------+
                  |         Diagnostic & Action Plan             |
                  |  Confidence %, Symptoms, Chemical & Organic  |
                  |  Remedies, Multilingual (EN/HI/MR) Advice,   |
                  |  Downloadable Prescription & Field Logs      |
                  +----------------------------------------------+
```

---

## 🗄️ Relational SQL Database Schema (`plant_crop.db`)

1. **`diseases`**: Comprehensive agronomic knowledge base for all 38 classes.
   - `id`, `class_key`, `crop`, `disease_name`, `pathogen_type`, `severity`, `is_healthy`, `symptoms`, `chemical_treatment`, `organic_treatment`, `prevention`.
2. **`fields`**: Registered agricultural farm plots and growers.
   - `id`, `field_name`, `farmer_name`, `location`, `crop_planted`, `acreage`, `soil_type`, `created_at`.
3. **`predictions`**: Historical audit log of every leaf scanned.
   - `id`, `timestamp`, `field_id` (FK), `image_name`, `predicted_class_key` (FK), `confidence`, `top2_class_key`, `top2_confidence`, `top3_class_key`, `top3_confidence`, `status`, `notes`.
4. **`treatments_applied`**: Field intervention records.
   - `id`, `prediction_id` (FK), `field_id` (FK), `action_taken`, `applied_by`, `applied_at`, `cost_incurred`, `notes`.

---

## 📁 Project Structure

| File | Type | Description |
|---|---|---|
| `database.py` | **SQL Core** | Schema creation, automated seeding, connection management, treatment logging, and aggregate SQL analytical queries. |
| `db_cli.py` | **SQL CLI** | Command-line tool to query tables, view analytics, and run interactive SQL REPL. |
| `config.py` | **Config** | Central paths (`DATA_DIR`, `MODEL_PATH`, `DB_PATH`) and training hyperparameters. |
| `utils.py` | **Utilities** | Dataset loaders, class label helpers, lesion segmentation, and multilingual advisory engine. |
| `predict.py` | **Inference** | Predicts leaf disease from image, computes lesion coverage %, and logs results to SQLite. |
| `train.py` | **Training** | MobileNetV2 transfer learning with native Rescaling preprocessing. |
| `evaluate.py` | **Metrics** | Generates classification report, confusion matrix, and performance metrics. |
| `app.py` | **Web UI** | 6-tab Streamlit dashboard with plant crop disease detection, lesion heatmap, prescription download, and SQL console. |

---

## 🚀 Quickstart & Usage

### 1. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
**Features in the 🔬 Plant Crop Disease Detection Section:**
- 🌿 **Curated Disease Catalog:** Grouped by 14 crop species (Apple, Corn, Grape, Potato, Tomato, Pepper, etc.) to immediately test any of the 38 diseases.
- 📷 **Multi-Modal Image Input:** Support for dataset samples, drag-and-drop file upload (JPG/PNG), and live camera capture.
- 🎯 **AI Diagnosis & Severity Meter:** MobileNetV2 prediction with infection severity percentage (% leaf surface infected).
- 🔍 **Explainable AI Lesion Heatmap:** Computer vision segmentation overlay highlighting diseased necrotic lesions on the leaf blade.
- 💊 **Agronomist Clinical Prescription:** Emergency 24h protocol, chemical control (exact active ingredients and dosage), and organic/bio-control management.
- 🌐 **Multilingual Regional Advisories:** Diagnostic advice available in **English**, **हिंदी (Hindi)**, and **मराठी (Marathi)**.
- 📄 **Prescription Download:** One-click download of clinical diagnostic reports (`.txt`) for farmers and field agronomists.
- 💾 **Field Action Logging:** Directly record chemical spray actions into the SQLite database table `treatments_applied`.

---

### 2. Run Predictions via Python CLI
```bash
# Single image diagnosis with lesion severity and multilingual advice (logs to SQLite)
python predict.py "data/plantvillage dataset/color/Apple___Apple_scab/00075aa8-d81a-4184-8541-b692b78d398a___FREC_Scab 3335.JPG"

# Link diagnosis to a specific field plot ID
python predict.py "path/to/leaf.jpg" --field 1 --notes "Inspected after rain"
```

---

### 3. Query the Database via SQL CLI (`db_cli.py`)
```bash
# List all SQLite tables and row counts
python db_cli.py --list-tables

# View aggregate agricultural analytics report
python db_cli.py --analytics

# View recent leaf inspections
python db_cli.py --recent-scans

# Execute a custom SQL query
python db_cli.py --query "SELECT crop, COUNT(*) as cnt FROM diseases WHERE is_healthy = 0 GROUP BY crop ORDER BY cnt DESC;"

# Launch interactive SQL REPL terminal
python db_cli.py --interactive
```

---

### 4. Train or Fine-Tune the CNN Model
```bash
# Quick test run (few batches)
python train.py --epochs-head 2 --epochs-fine 1 --max-batches 50

# Full training run on all 54,305 images
python train.py
```
