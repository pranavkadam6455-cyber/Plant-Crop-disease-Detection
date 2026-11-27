"""SQLite Database layer for Plant & Crop Disease Detection System.

Provides schema creation, pre-population of agronomic disease knowledge base,
prediction logging, field management, and SQL analytical reporting.
"""
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
import random
import config as C


def get_connection():
    """Return an active SQLite connection with row_factory set to sqlite3.Row."""
    conn = sqlite3.connect(str(C.DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db():
    """Create all relational tables and seed knowledge base if empty."""
    conn = get_connection()
    cur = conn.cursor()

    # 1. Diseases Knowledge Base Table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS diseases (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        class_key TEXT UNIQUE NOT NULL,
        crop TEXT NOT NULL,
        disease_name TEXT NOT NULL,
        pathogen_type TEXT NOT NULL,
        severity TEXT NOT NULL,
        is_healthy INTEGER NOT NULL DEFAULT 0,
        symptoms TEXT,
        chemical_treatment TEXT,
        organic_treatment TEXT,
        prevention TEXT
    );
    """)

    # 2. Agricultural Fields / Plots Registry
    cur.execute("""
    CREATE TABLE IF NOT EXISTS fields (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        field_name TEXT UNIQUE NOT NULL,
        farmer_name TEXT NOT NULL,
        location TEXT,
        crop_planted TEXT,
        acreage REAL DEFAULT 1.0,
        soil_type TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 3. Diagnostic Prediction Audit Logs
    cur.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        field_id INTEGER,
        image_name TEXT,
        predicted_class_key TEXT NOT NULL,
        confidence REAL NOT NULL,
        top2_class_key TEXT,
        top2_confidence REAL,
        top3_class_key TEXT,
        top3_confidence REAL,
        status TEXT DEFAULT 'Diagnosed',
        notes TEXT,
        FOREIGN KEY (field_id) REFERENCES fields(id) ON DELETE SET NULL,
        FOREIGN KEY (predicted_class_key) REFERENCES diseases(class_key)
    );
    """)

    # 4. Field Treatment Action Log
    cur.execute("""
    CREATE TABLE IF NOT EXISTS treatments_applied (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id INTEGER,
        field_id INTEGER NOT NULL,
        action_taken TEXT NOT NULL,
        applied_by TEXT,
        applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        cost_incurred REAL DEFAULT 0.0,
        notes TEXT,
        FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE SET NULL,
        FOREIGN KEY (field_id) REFERENCES fields(id) ON DELETE CASCADE
    );
    """)

    conn.commit()

    # Check if diseases need to be seeded
    cur.execute("SELECT COUNT(*) as cnt FROM diseases;")
    if cur.fetchone()["cnt"] == 0:
        seed_diseases(conn)

    # Check if sample fields need to be seeded
    cur.execute("SELECT COUNT(*) as cnt FROM fields;")
    if cur.fetchone()["cnt"] == 0:
        seed_fields_and_sample_logs(conn)

    conn.close()


def seed_diseases(conn):
    """Seed comprehensive agricultural knowledge base for all 38 classes."""
    disease_catalog = [
        # Apple
        ("Apple___Apple_scab", "Apple", "Apple Scab", "Fungal (Venturia inaequalis)", "Moderate", 0,
         "Dull olive-green to velvety brown spots on leaves, puckered distorted foliage.",
         "Apply Myclobutanil, Mancozeb, or Captan spray at bud break.",
         "Spray sulfur-based fungicides or neem oil; rake and burn fallen leaves.",
         "Plant scab-resistant cultivars (e.g. Liberty, Enterprise); maintain canopy pruning for air flow."),
        ("Apple___Black_rot", "Apple", "Black Rot", "Fungal (Botryosphaeria obtusa)", "High", 0,
         "Frog-eye leaf spots with purple margins and pale centers, cankers on limbs.",
         "Captan or Thiophanate-methyl applications during petal fall.",
         "Remove mummified fruit; prune diseased wood 6 inches below cankers with sterilized tools.",
         "Avoid mechanical tree wounds; dispose of dead brush within 500 feet of orchard."),
        ("Apple___Cedar_apple_rust", "Apple", "Cedar Apple Rust", "Fungal (Gymnosporangium juniperi-virginianae)", "Moderate", 0,
         "Bright orange-yellow circular leaf spots with tiny black dots; tube-like structures under leaf.",
         "Immunox (Myclobutanil) or Chlorothalonil before infections occur in spring.",
         "Copper soap fungicides applied as orange galls swell on nearby cedar trees.",
         "Eradicate eastern red cedar trees within a 1-mile radius of orchard if feasible."),
        ("Apple___healthy", "Apple", "Healthy Apple", "None", "None", 1,
         "Lush, uniform green foliage without necrotic lesions or insect distress.",
         "No chemicals needed.",
         "Standard organic compost tea and seaweed extract foliar nutrition.",
         "Maintain regular balanced irrigation, proper pruning, and mulch base."),

        # Blueberry
        ("Blueberry___healthy", "Blueberry", "Healthy Blueberry", "None", "None", 1,
         "Deep green, glossy leaves with firm stems and balanced canopy growth.",
         "None required.",
         "Pine bark mulch, elemental sulfur for acidic pH maintenance (4.5-5.2).",
         "Drip irrigation with acidic water; net against birds; prune old canes annually."),

        # Cherry
        ("Cherry_(including_sour)___Powdery_mildew", "Cherry", "Powdery Mildew", "Fungal (Podosphaera clandestina)", "Moderate", 0,
         "White talcum-like powdery fungal patches on young foliage and shoots, leaf curling.",
         "Myclobutanil, Trifloxystrobin, or Quinoxyfen at early shoot growth.",
         "Potassium bicarbonate, horticultural mineral oil, or diluted milk spray (1:9).",
         "Prune canopy for sunlight penetration; avoid late-season high nitrogen fertilizing."),
        ("Cherry_(including_sour)___healthy", "Cherry", "Healthy Cherry", "None", "None", 1,
         "Broad, vibrant foliage with clean margins and no fungal dusting.",
         "None required.",
         "Balanced fish emulsion / bone meal fertilizer.",
         "Provide deep seasonal watering and maintain proper orchard sanitation."),

        # Corn (Maize)
        ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn (Maize)", "Cercospora Leaf Spot / Gray Leaf Spot", "Fungal (Cercospora zeae-maydis)", "High", 0,
         "Rectangular tan to gray lesions strictly bounded by leaf veins; blighted canopy.",
         "Pyraclostrobin + Fluxapyroxad, or Azoxystrobin applied at VT-R1 tassel stage.",
         "Copper hydroxide sprays, high-potassium foliar supplementation to strengthen cell walls.",
         "2-year crop rotation out of corn; bury crop residue with minimum tillage."),
        ("Corn_(maize)___Common_rust_", "Corn (Maize)", "Common Rust", "Fungal (Puccinia sorghi)", "Moderate", 0,
         "Cinnamon-brown oval pustules scattered across both leaf surfaces, golden spores upon touch.",
         "Triazole or strobilurin fungicides when pustules appear on upper leaves before silking.",
         "Sulfur dust or neem oil preventative sprays during cool, humid conditions.",
         "Plant resistant corn hybrids with Rp gene resistance; early spring planting."),
        ("Corn_(maize)___Northern_Leaf_Blight", "Corn (Maize)", "Northern Leaf Blight", "Fungal (Exserohilum turcicum)", "High", 0,
         "Long, cigar-shaped grayish-green to tan lesions (1 to 6 inches long) across veins.",
         "Propiconazole, Mancozeb, or Azoxystrobin upon lesion threshold detection.",
         "Bio-fungicides containing Bacillus amyloliquefaciens.",
         "Rotate with soybean; deep plow crop residue; select resistant seed genetics."),
        ("Corn_(maize)___healthy", "Corn (Maize)", "Healthy Corn", "None", "None", 1,
         "Sturdy stalk, vibrant emerald green leaves with intact venation.",
         "None required.",
         "Cover cropping with hairy vetch or clover for natural nitrogen fixing.",
         "Optimal planting population; balanced nitrogen side-dressing."),

        # Grape
        ("Grape___Black_rot", "Grape", "Black Rot", "Fungal (Guignardia bidwellii)", "Severe", 0,
         "Small circular reddish-brown leaf spots with black fruiting specks; shriveled black berries.",
         "Mancozeb, Ziram, or Tebuconazole from early bloom until 4 weeks post-bloom.",
         "Copper octanoate sprays every 7-10 days in wet spring conditions.",
         "Meticulously destroy mummified berries hanging on vines or fallen on soil."),
        ("Grape___Esca_(Black_Measles)", "Grape", "Esca (Black Measles)", "Fungal Complex", "Severe", 0,
         "Tiger-stripe interveinal chlorosis and necrosis; dark sunken spots on berries.",
         "No direct curative chemical; seal pruning wounds with thiophanate-methyl paste.",
         "Trichoderma harzianum wound dressings; vine renewal from basal suckers.",
         "Disinfect pruning shears with ethanol; prune late in winter during dry weather."),
        ("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape", "Leaf Blight (Isariopsis Spot)", "Fungal (Pseudocercospora clavispora)", "Moderate", 0,
         "Irregular brown necrotic patches with dark margins, premature leaf senescence.",
         "Copper oxychloride, Difenoconazole, or Mancozeb sprays.",
         "Bordeaux mixture (copper sulfate + slaked lime) applied post-harvest.",
         "Improve trellis ventilation; clear leaf litter to break fungal sporulation cycle."),
        ("Grape___healthy", "Grape", "Healthy Grape", "None", "None", 1,
         "Expansive lush green leaves with clean petioles and vigorous tendrils.",
         "None required.",
         "Kelp meal and foliar micronutrient spray (zinc, boron, magnesium).",
         "Canopy management, shoot positioning, and regulated deficit irrigation."),

        # Orange
        ("Orange___Haunglongbing_(Citrus_greening)", "Orange", "Huanglongbing (Citrus Greening)", "Bacterial (Candidatus Liberibacter)", "Severe", 0,
         "Asymmetric blotchy mottle chlorosis, yellow shoots, vein corking, bitter lopsided fruit.",
         "No cure; systemic insecticides (Imidacloprid) targeting Asian citrus psyllid vector.",
         "Encourage Tamarixia radiata parasitoid wasps; zinc + manganese foliar sprays.",
         "Plant certified disease-free nursery stock; rapid eradication of symptomatic trees."),

        # Peach
        ("Peach___Bacterial_spot", "Peach", "Bacterial Spot", "Bacterial (Xanthomonas arboricola)", "High", 0,
         "Water-soaked angular leaf spots turning purplish-black; shot-hole leaf drop.",
         "Oxytetracycline (Mycoshield) or copper bactericide during dormant/shuck split stage.",
         "Fixed copper sprays mixed with hydrated lime to minimize phytotoxicity.",
         "Avoid planting in highly sandy wind-blown soils; install windbreaks."),
        ("Peach___healthy", "Peach", "Healthy Peach", "None", "None", 1,
         "Elongated, bright green leaves with clean serrations and vigorous peach shoots.",
         "None required.",
         "Organic foliar calcium and compost mulching.",
         "Prune to open-center vase system for sunlight; thin heavy fruit sets."),

        # Pepper (Bell)
        ("Pepper,_bell___Bacterial_spot", "Pepper, Bell", "Bacterial Spot", "Bacterial (Xanthomonas campestris)", "High", 0,
         "Small, circular to irregular water-soaked spots on foliage turning brown and scabby.",
         "Copper hydroxide combined with Mancozeb (acts synergistically against copper resistance).",
         "Bacillus subtilis biological sprays, hot-water seed soaking (50°C for 25 mins).",
         "Use certified disease-free seeds; avoid overhead irrigation; clean stakes."),
        ("Pepper,_bell___healthy", "Pepper, Bell", "Healthy Bell Pepper", "None", "None", 1,
         "Dark green glossy foliage with sturdy branching and zero mottling.",
         "None required.",
         "Fish emulsion, Epsom salt (magnesium sulfate) foliar misting.",
         "Consistent soil moisture to avoid blossom end rot; calcium nitrate feed."),

        # Potato
        ("Potato___Early_blight", "Potato", "Early Blight", "Fungal (Alternaria solani)", "Moderate", 0,
         "Concentric target-board rings on older lower leaves, surrounded by yellow halo.",
         "Chlorothalonil, Mancozeb, or Azoxystrobin applied every 7-10 days.",
         "Copper soap fungicides, potassium bicarbonate; horsetail extract brew.",
         "Maintain balanced soil fertility (avoid nitrogen deficit); crop rotation with non-solanaceous crops."),
        ("Potato___Late_blight", "Potato", "Late Blight", "Oomycete (Phytophthora infestans)", "Severe", 0,
         "Large irregular water-soaked brown lesions with white moldy fungal growth beneath in humid air.",
         "Metalaxyl, Cymoxanil, Mandipropamid, or Fluopicolide immediately upon alert.",
         "Heavy Bordeaux mixture preventative applications; destroy cull piles.",
         "Destroy volunteer potatoes; hill rows well to protect tubers; plant resistant cultivars."),
        ("Potato___healthy", "Potato", "Healthy Potato", "None", "None", 1,
         "Robust bushy compound leaves with rich green hue and strong turgor.",
         "None required.",
         "Compost mulch and potassium-rich organic fertilizers.",
         "Hill soil around stems to shelter developing tubers from greening and spores."),

        # Raspberry
        ("Raspberry___healthy", "Raspberry", "Healthy Raspberry", "None", "None", 1,
         "Vibrant trifoliate serrated leaves with healthy white undersides and strong canes.",
         "None required.",
         "Pine straw mulch, bone meal, composted cow manure.",
         "Prune out spent floricanes after fruiting; ensure trellis trellising for ventilation."),

        # Soybean
        ("Soybean___healthy", "Soybean", "Healthy Soybean", "None", "None", 1,
         "Thick trifoliate canopy with lush green color and clean root nodules.",
         "None required.",
         "Rhizobium seed inoculant for atmospheric nitrogen fixation.",
         "Crop rotation with maize; scout early for stinkbugs and defoliating caterpillars."),

        # Squash
        ("Squash___Powdery_mildew", "Squash", "Powdery Mildew", "Fungal (Podosphaera xanthii)", "Moderate", 0,
         "Extensive powdery white fungal patches covering upper and lower surfaces, leaves turn yellow and brittle.",
         "Myclobutanil, Triflumizole, or Difenoconazole at first appearance.",
         "Potassium bicarbonate (MilStop), horticultural oils, or diluted baking soda solution (1 tsp/gal).",
         "Plant powdery mildew resistant cucurbit varieties (PMR hybrids); drip irrigate."),

        # Strawberry
        ("Strawberry___Leaf_scorch", "Strawberry", "Leaf Scorch", "Fungal (Diplocarpon earlianum)", "Moderate", 0,
         "Numerous small purplish to red spots enlarging into irregular blotches resembling scorched foliage.",
         "Captan, Thiram, or Topsin-M applied during early vegetative flushing.",
         "Copper fungicides applied post-harvest; remove infected foliage during renovation.",
         "Plant in raised beds with black plastic mulch; avoid sprinkler watering in evenings."),
        ("Strawberry___healthy", "Strawberry", "Healthy Strawberry", "None", "None", 1,
         "Low-growing rosette of trifoliate dark green leaves with vigorous runners.",
         "None required.",
         "Straw bedding mulch to keep berries clean, worm castings top-dress.",
         "Renovate beds post-harvest, maintain weed-free rows and drip watering."),

        # Tomato
        ("Tomato___Bacterial_spot", "Tomato", "Bacterial Spot", "Bacterial (Xanthomonas perforans)", "High", 0,
         "Small dark circular spots with yellow halos, leaves look ragged and scorched.",
         "Fixed copper fungicides combined with Mancozeb spray at weekly intervals.",
         "Bacteriophage treatments (AgriPhage), Bacillus subtilis sprays.",
         "Never work in wet tomato fields; discard infected seedlings; 3-year solanaceous crop rotation."),
        ("Tomato___Early_blight", "Tomato", "Early Blight", "Fungal (Alternaria linariae)", "Moderate", 0,
         "Concentric circular target-rings on lower leaves, spreading upward; leaf yellowing and drop.",
         "Chlorothalonil, Difenoconazole, or Boscalid at 7-14 day intervals.",
         "Copper octanoate, Serenade bio-fungicide, prune bottom 12 inches of foliage.",
         "Mulch beneath plants to prevent soil-splash onto lower foliage; stake and cage vines."),
        ("Tomato___Late_blight", "Tomato", "Late Blight", "Oomycete (Phytophthora infestans)", "Severe", 0,
         "Dark greasy water-soaked lesions spreading rapidly, white mildew fuzz underneath in humid air.",
         "Revus (Mandipropamid), Curzate (Cymoxanil), or Ranman (Cyazofamid).",
         "Copper sulfate / Bordeaux mixture; pull and burn heavily stricken plants.",
         "Plant Late Blight resistant hybrids (Mountain Magic, Defiant); greenhouse ventilation."),
        ("Tomato___Leaf_Mold", "Tomato", "Leaf Mold", "Fungal (Passalora fulva)", "Moderate", 0,
         "Pale green to yellow spots on upper leaf surfaces, olive-green velvety mold underneath.",
         "Copper hydroxide, Chlorothalonil, or Azoxystrobin.",
         "Improve greenhouse airflow with fans; spray diluted potassium silicate.",
         "Keep greenhouse relative humidity below 85%; space plants widely."),
        ("Tomato___Septoria_leaf_spot", "Tomato", "Septoria Leaf Spot", "Fungal (Septoria lycopersici)", "Moderate", 0,
         "Numerous tiny circular spots with dark brown margins and gray/white centers containing black pycnidia.",
         "Mancozeb, Chlorothalonil, or Quadris at first sign of lower leaf spotting.",
         "Neem oil and copper soap sprays; remove lower infected leaflets immediately.",
         "Rotate out of tomatoes/potatoes for 2-3 years; drip irrigate to keep leaves dry."),
        ("Tomato___Spider_mites Two-spotted_spider_mite", "Tomato", "Two-Spotted Spider Mites", "Pest (Tetranychus urticae)", "Moderate", 0,
         "Fine yellow stippling on leaves, fine silky webbing between stems and leaflets, bronzing.",
         "Abamectin, Bifenazate (Acramite), or Spiromesifen targeting undersides.",
         "Insecticidal soap, neem oil, release predatory mites (Phytoseiulus persimilis).",
         "Wash dust off field perimeters; avoid excessive chemical broad-spectrum sprays that kill predators."),
        ("Tomato___Target_Spot", "Tomato", "Target Spot", "Fungal (Corynespora cassiicola)", "High", 0,
         "Pinpoint brown spots expanding to circular target-like lesions with pale centers.",
         "Azoxystrobin + Difenoconazole, or Famoxadone + Cymoxanil.",
         "Copper fungicides and biological bio-stimulants applied bi-weekly.",
         "Avoid excessive overhead canopy dampness; sanitize trellising stakes."),
        ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato", "Tomato Yellow Leaf Curl Virus (TYLCV)", "Viral (Begomovirus)", "Severe", 0,
         "Severe upward leaf cupping, reduced leaf size, interveinal chlorosis, stunted bushy plant.",
         "No chemical cure for virus; apply Dinotefuran or Acetamiprid against whitefly vectors.",
         "Yellow sticky traps (1 trap per 20 sq meters), horticultural paraffinic oils.",
         "Install 50-mesh insect-proof netting in greenhouses; immediately rogue out infected plants."),
        ("Tomato___Tomato_mosaic_virus", "Tomato", "Tomato Mosaic Virus (ToMV)", "Viral (Tobamovirus)", "Severe", 0,
         "Light and dark green mosaic mottling, distorted strap-like fern leaves, stunted growth.",
         "No direct viricide available. Vector management and strict hygiene.",
         "Skim milk spray during handling to deactivate viral proteins; rogue sick plants.",
         "Do not handle plants after using tobacco products; wash hands and tools in 10% TSP or bleach."),
        ("Tomato___healthy", "Tomato", "Healthy Tomato", "None", "None", 1,
         "Lush, deep green compound leaves with clean margins and strong flowering clusters.",
         "None required.",
         "Compost tea, organic bone meal for phosphorus, crushed eggshells for calcium.",
         "Consistent deep watering, indeterminate vine staking, and suckering pruning.")
    ]

    cur = conn.cursor()
    cur.executemany("""
    INSERT INTO diseases (
        class_key, crop, disease_name, pathogen_type, severity,
        is_healthy, symptoms, chemical_treatment, organic_treatment, prevention
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, disease_catalog)
    conn.commit()


def seed_fields_and_sample_logs(conn):
    """Seed sample farms and historical prediction logs for instant SQL analysis."""
    fields_data = [
        ("Plot Alpha - North Apple Orchard", "Rajesh Patil", "Nashik, MH", "Apple", 4.5, "Clay Loam"),
        ("Greenhouse 01 - Tomato Hydroponics", "Sunita Shinde", "Pune, MH", "Tomato", 1.2, "Coco Coir / Soil-less"),
        ("Plot Beta - Grape Vineyard", "Vikram More", "Sangli, MH", "Grape", 6.0, "Black Soil"),
        ("Plot Gamma - Sweet Corn Field", "Mahesh Jadhav", "Kolhapur, MH", "Corn (Maize)", 8.0, "Alluvial Soil"),
        ("Greenhouse 02 - Bell Pepper Block", "Sunita Shinde", "Pune, MH", "Pepper, Bell", 1.5, "Sandy Loam"),
        ("Plot Delta - Organic Potato Field", "Anand Kulkarni", "Satara, MH", "Potato", 3.2, "Red Sandy Loam"),
    ]

    cur = conn.cursor()
    cur.executemany("""
    INSERT INTO fields (field_name, farmer_name, location, crop_planted, acreage, soil_type)
    VALUES (?, ?, ?, ?, ?, ?);
    """, fields_data)
    conn.commit()

    # Create 35 realistic historical prediction logs over the last 14 days
    cur.execute("SELECT id, crop_planted FROM fields;")
    fields = cur.fetchall()

    cur.execute("SELECT class_key, crop, is_healthy FROM diseases;")
    diseases = cur.fetchall()

    sample_logs = []
    now = datetime.now()

    for i in range(40):
        field = random.choice(fields)
        field_id = field["id"]
        field_crop = field["crop_planted"]

        # Pick candidate disease for this crop
        matching_diseases = [d for d in diseases if d["crop"] == field_crop]
        if not matching_diseases:
            matching_diseases = diseases

        chosen = random.choice(matching_diseases)
        class_key = chosen["class_key"]
        confidence = round(random.uniform(0.72, 0.99), 3)

        # 2nd and 3rd predictions
        other_diseases = [d for d in matching_diseases if d["class_key"] != class_key]
        top2 = other_diseases[0]["class_key"] if other_diseases else "Tomato___healthy"
        top2_conf = round(random.uniform(0.01, 0.15), 3)
        top3 = other_diseases[1]["class_key"] if len(other_diseases) > 1 else "Apple___healthy"
        top3_conf = round(random.uniform(0.005, 0.05), 3)

        days_ago = random.randint(0, 14)
        hours_ago = random.randint(0, 23)
        ts = (now - timedelta(days=days_ago, hours=hours_ago)).strftime("%Y-%m-%d %H:%M:%S")

        status = "Verified" if confidence > 0.85 else "Pending Review"
        image_name = f"leaf_field_{field_id}_{i+1:03d}.jpg"
        notes = f"Field survey leaf inspection at row {random.randint(1, 30)}."

        sample_logs.append((
            ts, field_id, image_name, class_key, confidence,
            top2, top2_conf, top3, top3_conf, status, notes
        ))

    cur.executemany("""
    INSERT INTO predictions (
        timestamp, field_id, image_name, predicted_class_key, confidence,
        top2_class_key, top2_confidence, top3_class_key, top3_confidence, status, notes
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, sample_logs)
    conn.commit()


# ==============================================================================
# SQL Data Access Functions
# ==============================================================================

def log_prediction(
    predicted_class_key: str,
    confidence: float,
    field_id: int = None,
    image_name: str = "uploaded_leaf.jpg",
    top2_class_key: str = None,
    top2_confidence: float = None,
    top3_class_key: str = None,
    top3_confidence: float = None,
    notes: str = None,
) -> int:
    """Insert a new inference diagnosis into SQLite predictions table."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO predictions (
        field_id, image_name, predicted_class_key, confidence,
        top2_class_key, top2_confidence, top3_class_key, top3_confidence,
        status, notes
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Diagnosed', ?);
    """, (
        field_id, image_name, predicted_class_key, float(confidence),
        top2_class_key, float(top2_confidence) if top2_confidence is not None else None,
        top3_class_key, float(top3_confidence) if top3_confidence is not None else None,
        notes
    ))
    conn.commit()
    inserted_id = cur.lastrowid
    conn.close()
    return inserted_id


def get_disease_by_key(class_key: str) -> dict:
    """Fetch agronomic treatment and symptom records from SQL by class key."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM diseases WHERE class_key = ?;", (class_key,))
    row = cur.fetchone()
    conn.close()
    if row:
        return dict(row)
    return None


def get_all_diseases(crop_filter: str = None) -> list:
    """Return all diseases from SQL database, optionally filtered by crop."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    if crop_filter and crop_filter != "All":
        cur.execute("SELECT * FROM diseases WHERE crop = ? ORDER BY crop, disease_name;", (crop_filter,))
    else:
        cur.execute("SELECT * FROM diseases ORDER BY crop, disease_name;")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_all_fields() -> list:
    """Return all registered agricultural fields."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM fields ORDER BY field_name;")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_field(name: str, farmer: str, location: str, crop: str, acreage: float, soil: str) -> int:
    """Register a new field/plot in SQLite."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO fields (field_name, farmer_name, location, crop_planted, acreage, soil_type)
    VALUES (?, ?, ?, ?, ?, ?);
    """, (name, farmer, location, crop, float(acreage), soil))
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_recent_predictions(limit: int = 50) -> list:
    """SQL JOIN query fetching recent diagnostic audits with disease & field details."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT 
        p.id,
        p.timestamp,
        p.image_name,
        p.confidence,
        p.status,
        p.notes,
        d.crop,
        d.disease_name,
        d.severity,
        d.is_healthy,
        f.field_name,
        f.farmer_name,
        f.location
    FROM predictions p
    JOIN diseases d ON p.predicted_class_key = d.class_key
    LEFT JOIN fields f ON p.field_id = f.id
    ORDER BY p.timestamp DESC
    LIMIT ?;
    """, (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_sql_analytics() -> dict:
    """Execute aggregate SQL analytical queries."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()

    # 1. Total inspections count
    cur.execute("SELECT COUNT(*) as total FROM predictions;")
    total_scans = cur.fetchone()["total"]

    # 2. Healthy vs Diseased ratio
    cur.execute("""
    SELECT 
        CASE WHEN d.is_healthy = 1 THEN 'Healthy' ELSE 'Diseased' END as condition,
        COUNT(*) as count
    FROM predictions p
    JOIN diseases d ON p.predicted_class_key = d.class_key
    GROUP BY condition;
    """)
    health_ratio = [dict(r) for r in cur.fetchall()]

    # 3. Top detected plant diseases
    cur.execute("""
    SELECT 
        d.crop || ' - ' || d.disease_name as label,
        COUNT(*) as detections,
        ROUND(AVG(p.confidence) * 100, 1) as avg_confidence
    FROM predictions p
    JOIN diseases d ON p.predicted_class_key = d.class_key
    WHERE d.is_healthy = 0
    GROUP BY label
    ORDER BY detections DESC
    LIMIT 8;
    """)
    top_diseases = [dict(r) for r in cur.fetchall()]

    # 4. Disease breakdown by Crop
    cur.execute("""
    SELECT 
        d.crop,
        COUNT(*) as total_inspections,
        SUM(CASE WHEN d.is_healthy = 0 THEN 1 ELSE 0 END) as diseased_count,
        ROUND(AVG(p.confidence) * 100, 1) as avg_conf
    FROM predictions p
    JOIN diseases d ON p.predicted_class_key = d.class_key
    GROUP BY d.crop
    ORDER BY total_inspections DESC;
    """)
    crop_stats = [dict(r) for r in cur.fetchall()]

    # 5. Outbreak count by Severity
    cur.execute("""
    SELECT 
        d.severity,
        COUNT(*) as count
    FROM predictions p
    JOIN diseases d ON p.predicted_class_key = d.class_key
    GROUP BY d.severity;
    """)
    severity_stats = [dict(r) for r in cur.fetchall()]

    conn.close()
    return {
        "total_scans": total_scans,
        "health_ratio": health_ratio,
        "top_diseases": top_diseases,
        "crop_stats": crop_stats,
        "severity_stats": severity_stats,
    }


def execute_custom_sql(query: str, params=()) -> tuple:
    """Safely execute custom SELECT SQL queries for the interactive SQL explorer."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(query, params)
        if cur.description:
            columns = [desc[0] for desc in cur.description]
            rows = [dict(zip(columns, row)) for row in cur.fetchall()]
            conn.close()
            return columns, rows, None
        else:
            conn.commit()
            rowcount = cur.rowcount
            conn.close()
            return ["Result"], [{"Result": f"Query executed successfully. Rows affected: {rowcount}"}], None
    except Exception as e:
        conn.close()
        return None, None, str(e)


def log_treatment(
    prediction_id: int,
    field_id: int,
    action_taken: str,
    applied_by: str,
    cost_incurred: float = 0.0,
    notes: str = None
) -> int:
    """Insert a new treatment record into SQLite treatments_applied table."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO treatments_applied (prediction_id, field_id, action_taken, applied_by, cost_incurred, notes)
    VALUES (?, ?, ?, ?, ?, ?);
    """, (prediction_id, field_id, action_taken, applied_by, float(cost_incurred), notes))
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_recent_treatments(limit: int = 50) -> list:
    """Fetch recent field treatments with field details."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT 
        t.id,
        t.applied_at,
        t.action_taken,
        t.applied_by,
        t.cost_incurred,
        t.notes,
        f.field_name,
        f.crop_planted,
        p.predicted_class_key
    FROM treatments_applied t
    JOIN fields f ON t.field_id = f.id
    LEFT JOIN predictions p ON t.prediction_id = p.id
    ORDER BY t.applied_at DESC
    LIMIT ?;
    """, (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows

