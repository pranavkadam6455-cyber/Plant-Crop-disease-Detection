"""AgroScan AI - Advanced Plant & Crop Disease Detection & SQL Management System.

Powered by Python (MobileNetV2 Deep Learning, Lesion Segmentation) and SQL (SQLite Relational Database).
Run with:
    streamlit run app.py
"""
import time
from pathlib import Path
from datetime import datetime
import pandas as pd
import streamlit as st
from PIL import Image

import config as C
import database
from predict import predict_image
from utils import pretty, analyze_leaf_lesions, get_multilingual_advice

st.set_page_config(
    page_title="AgroScan AI - Plant Crop Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize database schema & initial seed if not already present
database.init_db()

# Custom CSS styling for agricultural diagnostic platform
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1b5e20;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #444;
        margin-bottom: 1.2rem;
    }
    .diag-card {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 1.2rem;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .badge-severe { background-color: #ffebee; color: #c62828; border: 1px solid #ffcdd2; padding: 4px 10px; border-radius: 999px; font-weight: 600; font-size: 0.85rem; }
    .badge-moderate { background-color: #fff3e0; color: #ef6c00; border: 1px solid #ffe0b2; padding: 4px 10px; border-radius: 999px; font-weight: 600; font-size: 0.85rem; }
    .badge-healthy { background-color: #e8f5e9; color: #2e7d32; border: 1px solid #c8e6c9; padding: 4px 10px; border-radius: 999px; font-weight: 600; font-size: 0.85rem; }
    .metric-box {
        background: #f9fbf9;
        border: 1px solid #dcedc8;
        border-radius: 8px;
        padding: 0.8rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar with system metadata
with st.sidebar:
    st.image("https://img.icons8.com/color/96/plant-under-sun.png", width=65)
    st.markdown("### **AgroScan AI**")
    st.caption("AI-powered Plant Crop Disease Detection & Relational Farm Audit System")
    st.divider()

    st.markdown("#### **🗄️ Relational Database Status**")
    db_file = C.DB_PATH
    st.success(f"**SQLite Database:** `{db_file.name}`")

    conn = database.get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) as c FROM diseases;")
    n_diseases = cur.fetchone()["c"]
    cur.execute("SELECT COUNT(*) as c FROM predictions;")
    n_preds = cur.fetchone()["c"]
    cur.execute("SELECT COUNT(*) as c FROM fields;")
    n_fields = cur.fetchone()["c"]
    cur.execute("SELECT COUNT(*) as c FROM treatments_applied;")
    n_treatments = cur.fetchone()["c"]
    conn.close()

    st.write(f"- **Pathology Knowledge Base:** `{n_diseases}` conditions")
    st.write(f"- **Total Scans Logged:** `{n_preds}` inspections")
    st.write(f"- **Registered Farm Plots:** `{n_fields}` fields")
    st.write(f"- **Treatments Recorded:** `{n_treatments}` actions")
    st.divider()

    st.markdown("#### **🌾 14 Monitored Crops**")
    st.markdown("""
    🍎 **Apple** &nbsp;|&nbsp; 🫐 **Blueberry** &nbsp;|&nbsp; 🍒 **Cherry**  
    🌽 **Corn (Maize)** &nbsp;|&nbsp; 🍇 **Grape** &nbsp;|&nbsp; 🍊 **Orange**  
    🍑 **Peach** &nbsp;|&nbsp; 🫑 **Bell Pepper** &nbsp;|&nbsp; 🥔 **Potato**  
    🍓 **Strawberry** &nbsp;|&nbsp; 🍅 **Tomato**  
    🌱 **Soybean** &nbsp;|&nbsp; **Squash** &nbsp;|&nbsp; **Raspberry**
    """)
    st.caption("Covers 38 distinct plant diseases and healthy crop stages.")

# Main Header
st.markdown('<div class="main-title">🌿 Plant & Crop Disease Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Automated Crop Pathology Diagnosis, Lesion Localization & Agronomic Prescription Management</div>', unsafe_allow_html=True)

# Navigation Tabs
tab_detection, tab_audit, tab_analytics, tab_kb, tab_sql, tab_fields = st.tabs([
    "🔬 Plant Crop Disease Detection",
    "🗄️ SQL Audit Trail",
    "📊 SQL Field Analytics",
    "📚 Agronomic Knowledge Base",
    "💻 Interactive SQL Console",
    "🌾 Farm & Field Registry",
])


# ==============================================================================
# TAB 1: Plant & Crop Disease Detection (Hero Section)
# ==============================================================================
with tab_detection:
    st.markdown("### 🔬 Plant Pathology Diagnostic & Treatment Prescription")
    st.caption("Upload, capture, or select a leaf photo. The neural network detects the crop and disease, highlights affected lesions, and generates an agronomist prescription.")

    col_input, col_result = st.columns([1, 1], gap="large")

    with col_input:
        st.markdown("#### **1. Leaf Image Input & Plot Association**")

        # Associate with registered agricultural plot
        fields = database.get_all_fields()
        field_options = {f["id"]: f"{f['field_name']} ({f['crop_planted']} - {f['farmer_name']})" for f in fields}
        field_options[0] = "General / Unassigned Field"

        selected_field_id = st.selectbox(
            "Associate with Farm Field / Plot (SQL Foreign Key):",
            options=list(field_options.keys()),
            format_func=lambda x: field_options[x],
            index=0 if 0 in field_options else 0,
        )
        selected_field_id = None if selected_field_id == 0 else selected_field_id

        obs_notes = st.text_input("Observation Remarks (optional):", placeholder="e.g. Signs of wilting and yellow halos observed on lower leaves")

        # Input source options
        input_source = st.radio(
            "Select Leaf Image Source:",
            ["Curated Disease Catalog (Dataset)", "Upload Leaf Photo", "Device Camera"],
            horizontal=True
        )

        img = None
        img_name = "leaf_image.jpg"

        if input_source == "Curated Disease Catalog (Dataset)":
            data_dir = C.DATA_DIR
            if data_dir.exists():
                all_subs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
                # Group by crop
                crops_found = sorted(list({pretty(s.name).split(" - ")[0] for s in all_subs}))
                chosen_crop = st.selectbox("Filter Catalog by Crop:", ["All Crops"] + crops_found)

                if chosen_crop == "All Crops":
                    matching_subs = all_subs
                else:
                    matching_subs = [s for s in all_subs if pretty(s.name).startswith(chosen_crop)]

                sample_choices = {}
                for s in matching_subs:
                    files = list(s.glob("*.jpg")) + list(s.glob("*.JPG")) + list(s.glob("*.png"))
                    if files:
                        sample_choices[pretty(s.name)] = str(files[0])

                chosen_label = st.selectbox("Select Condition to Test:", list(sample_choices.keys()))
                img_path = sample_choices[chosen_label]
                img = Image.open(img_path)
                img_name = Path(img_path).name
            else:
                st.warning(f"Dataset directory not found at {data_dir}.")

        elif input_source == "Upload Leaf Photo":
            uploaded_file = st.file_uploader("Upload leaf photo (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
            if uploaded_file:
                img = Image.open(uploaded_file)
                img_name = uploaded_file.name

        else:
            cam_pic = st.camera_input("Snap a live photo of a single leaf")
            if cam_pic:
                img = Image.open(cam_pic)
                img_name = "live_camera_leaf.jpg"

        if img is not None:
            st.image(img, caption=f"Active Subject: {img_name}", use_container_width=True)

    with col_result:
        st.markdown("#### **2. Neural Network Diagnosis & Lesion Analysis**")

        if img is None:
            st.info("👈 Please choose a sample leaf or upload an image on the left to start the disease diagnosis.")
        else:
            with st.spinner("Analyzing foliage pathology with MobileNetV2..."):
                results = predict_image(
                    img,
                    top_k=3,
                    log_to_db=True,
                    field_id=selected_field_id,
                    notes=obs_notes,
                    image_name=img_name,
                )

            if results:
                best_label, conf, raw_name, info = results[0]
                db_id = info.get("db_log_id")
                is_healthy = "healthy" in best_label.lower()

                # Lesion Segmentation & Severity Estimation
                severity_pct, overlay_img, health_stage = analyze_leaf_lesions(img, is_healthy=is_healthy)

                # Visual Severity Badge
                severity_type = info.get("severity", "Moderate")
                if is_healthy:
                    badge_html = '<span class="badge-healthy">✅ HEALTHY CROP</span>'
                elif severity_type in ("Severe", "High"):
                    badge_html = f'<span class="badge-severe">🛑 {severity_type.upper()} INFECTION ALERT</span>'
                else:
                    badge_html = f'<span class="badge-moderate">⚠️ {severity_type.upper()} INFECTION</span>'

                st.markdown(f"### {best_label} &nbsp; {badge_html}", unsafe_allow_html=True)

                # Key Diagnostic KPI Metrics
                m1, m2, m3 = st.columns(3)
                m1.metric("AI Confidence", f"{conf:.1%}")
                m2.metric("Infection Severity", f"{severity_pct:.1f}%", help="Estimated leaf surface covered by lesions")
                m3.metric("Pathogen Type", info.get("pathogen", "N/A"))

                st.markdown(f"**Pathology Stage:** `{health_stage}`")
                st.write(info.get("summary", ""))

                if db_id:
                    st.markdown(f"""
                    <div style="background-color: #f1f8e9; border: 1px solid #aed581; padding: 0.4rem 0.8rem; border-radius: 6px; margin: 0.5rem 0;">
                        💾 <b>Saved to SQL Database:</b> Audit record <code>#{db_id}</code> stored in table <code>predictions</code>.
                    </div>
                    """, unsafe_allow_html=True)

                st.divider()

                # Dual Inspection View: Original vs Lesion Localization Overlay
                st.markdown("#### **Visual Lesion Localization (Explainable AI Heatmap)**")
                v1, v2 = st.columns(2)
                with v1:
                    st.image(img, caption="Original Input Leaf", use_container_width=True)
                with v2:
                    st.image(overlay_img, caption="Detected Lesion Mask (Amber/Red Overlay)", use_container_width=True)

                st.divider()

                # Top-3 Predictions Comparison
                st.markdown("#### **Differential Diagnosis (Top-3 Model Ranking)**")
                for label, p, raw, _ in results:
                    c1, c2 = st.columns([3, 1])
                    c1.write(f"**{label}**")
                    c2.write(f"`{p:.1%}`")
                    st.progress(float(p))

                st.divider()

                # Agronomist Clinical Prescription Plan
                st.markdown("#### **💊 Agronomist Clinical Prescription & Action Plan**")
                presc_tabs = st.tabs(["⚡ Emergency (24h)", "💊 Chemical Control", "🌿 Organic / Bio-Control", "🛡️ Cultural Prevention"])

                with presc_tabs[0]:
                    if is_healthy:
                        st.success("No emergency response needed. Crop foliage is vibrant.")
                    else:
                        st.warning("🚨 **Immediate 24-48 Hour Protocol:**")
                        st.markdown("""
                        1. **Rogue / Prune:** Immediately prune off and incinerate severely infected lower leaves. Do not compost them.
                        2. **Foliage Hygiene:** Avoid overhead sprinkler irrigation. Moisture on leaves accelerates fungal spore germination.
                        3. **Sanitize Tools:** Disinfect pruning shears with 70% isopropyl alcohol between plants.
                        """)

                with presc_tabs[1]:
                    st.markdown("**Registered Chemical Interventions (from SQL Database):**")
                    chem = info.get("chemical_treatment", "")
                    if chem:
                        st.info(f"**Dosage & Active Ingredients:** {chem}")
                    else:
                        st.write("No chemical treatment required.")

                with presc_tabs[2]:
                    st.markdown("**Bio-Fungicides & Organic Management:**")
                    org = info.get("organic_treatment", "")
                    if org:
                        st.success(f"**Organic Protocol:** {org}")
                    else:
                        st.write("Standard organic compost tea and seaweed extract foliar nutrition.")

                with presc_tabs[3]:
                    st.markdown("**Long-Term Field Prevention:**")
                    prev = info.get("prevention", "")
                    if prev:
                        st.write(prev)
                    else:
                        st.write("Maintain crop rotation and optimal spacing.")

                st.divider()

                # Multilingual Agricultural Advisory (English / Hindi / Marathi)
                st.markdown("#### **🌐 Multilingual Regional Advisory (इंग्रजी / हिंदी / मराठी)**")
                multi_adv = get_multilingual_advice(raw_name)
                lang_tab_en, lang_tab_hi, lang_tab_mr = st.tabs(["English 🇬🇧", "हिंदी (Hindi) 🇮🇳", "मराठी (Marathi) 🌾"])

                with lang_tab_en:
                    st.markdown(f"**Condition:** {multi_adv['en']['name']}")
                    st.write(f"**Status:** {multi_adv['en']['status']}")
                    st.info(f"**Advisory:** {multi_adv['en']['action']}")

                with lang_tab_hi:
                    st.markdown(f"**रोग पहचान:** {multi_adv['hi']['name']}")
                    st.write(f"**स्थिति:** {multi_adv['hi']['status']}")
                    st.info(f"**सलाह व उपचार:** {multi_adv['hi']['action']}")

                with lang_tab_mr:
                    st.markdown(f"**रोगाचे नाव:** {multi_adv['mr']['name']}")
                    st.write(f"**लक्षणे:** {multi_adv['mr']['status']}")
                    st.info(f"**कृषी सल्ला व फवारणी:** {multi_adv['mr']['action']}")

                st.divider()

                # Action Buttons: Download Prescription & Record Treatment into SQL
                st.markdown("#### **📋 Prescription Export & Field Action Logging**")
                act_col1, act_col2 = st.columns(2)

                with act_col1:
                    # Generate downloadable medical report
                    report_text = f"""======================================================================
AGROSCAN AI - CROP PATHOLOGY DIAGNOSTIC REPORT & PRESCRIPTION
======================================================================
Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Database Audit ID: #{db_id if db_id else 'N/A'}
Farm Field / Plot: {field_options.get(selected_field_id, 'Unassigned')}
Image Evaluated:  {img_name}

DIAGNOSTIC SUMMARY:
----------------------------------------------------------------------
Primary Diagnosis:    {best_label}
AI Model Confidence:  {conf:.2%}
Health Status:        {'Healthy' if is_healthy else 'Diseased'}
Severity Level:       {severity_type}
Lesion Coverage:      {severity_pct:.1f}% leaf surface affected
Pathology Stage:      {health_stage}
Pathogen Family:      {info.get('pathogen', 'N/A')}

SYMPTOMS / PATHOLOGY:
----------------------------------------------------------------------
{info.get('summary', 'N/A')}

RECOMMENDED TREATMENT SCHEDULE (FROM SQL DATABASE):
----------------------------------------------------------------------
1. Chemical Control:
   {info.get('chemical_treatment', 'None required.')}

2. Organic / Biological Control:
   {info.get('organic_treatment', 'Standard organic compost and neem foliar feed.')}

3. Cultural Prevention:
   {info.get('prevention', 'Ensure regular crop inspection and clean tools.')}

DIFFERENTIAL DIAGNOSIS (TOP-3 PROBABILITIES):
----------------------------------------------------------------------
"""
                    for idx_p, (lbl, pr, _, _) in enumerate(results, 1):
                        report_text += f"{idx_p}. {lbl:40s} : {pr*100:5.1f}%\n"

                    report_text += "\n======================================================================\n"
                    report_text += "Report certified by AgroScan AI Automated Diagnostic Engine.\n"

                    st.download_button(
                        label="📄 Download Diagnostic Prescription (.txt)",
                        data=report_text,
                        file_name=f"crop_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

                with act_col2:
                    with st.expander("💊 Record Treatment Applied to Field (SQL Log)"):
                        with st.form("quick_treatment_form"):
                            f_id_to_use = selected_field_id if selected_field_id else 1
                            t_action = st.text_input("Treatment Action Applied:", value=info.get("chemical_treatment", "Applied preventative fungicide spray")[:60])
                            t_by = st.text_input("Applied By (Farmer / Agronomist):", placeholder="e.g. Ramesh Patil")
                            t_cost = st.number_input("Cost Incurred (₹):", min_value=0.0, value=250.0, step=50.0)
                            t_notes = st.text_input("Notes:", placeholder="e.g. Sprayed with motorized knapsack sprayer in morning")
                            t_submit = st.form_submit_button("💾 Save Action to SQL treatments_applied")
                            if t_submit:
                                if not t_by:
                                    st.warning("Please specify who applied the treatment.")
                                else:
                                    tid = database.log_treatment(
                                        prediction_id=db_id,
                                        field_id=f_id_to_use,
                                        action_taken=t_action,
                                        applied_by=t_by,
                                        cost_incurred=t_cost,
                                        notes=t_notes,
                                    )
                                    st.success(f"Treatment logged into SQLite table `treatments_applied` [ID: #{tid}]!")


# ==============================================================================
# TAB 2: SQL Audit Trail
# ==============================================================================
with tab_audit:
    st.subheader("🗄️ Historical Plant Diagnostic Audits (SQL Table: `predictions`)")
    st.caption("Live query from SQLite database with full join across `predictions`, `diseases`, and `fields`.")

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        search_kw = st.text_input("Filter by Crop, Disease, or Farmer:", placeholder="e.g. Tomato, Late Blight, Patil")
    with col_f2:
        limit_rows = st.slider("Max Rows to Display:", min_value=10, max_value=200, value=50, step=10)

    recent_logs = database.get_recent_predictions(limit=limit_rows)
    if recent_logs:
        df_logs = pd.DataFrame(recent_logs)

        # Apply keyword filter
        if search_kw:
            mask = df_logs.apply(lambda row: search_kw.lower() in str(row).lower(), axis=1)
            df_logs = df_logs[mask]

        # Formatting
        df_logs["confidence"] = df_logs["confidence"].apply(lambda x: f"{x * 100:.1f}%")
        df_logs["condition"] = df_logs["is_healthy"].apply(lambda x: "Healthy" if x == 1 else "Diseased")

        cols_to_show = ["id", "timestamp", "crop", "disease_name", "condition", "severity", "confidence", "field_name", "farmer_name", "status", "notes"]
        cols_present = [c for c in cols_to_show if c in df_logs.columns]
        st.dataframe(df_logs[cols_present], use_container_width=True, hide_index=True)

        csv = df_logs[cols_present].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Audit Log to CSV",
            data=csv,
            file_name="crop_diagnostic_audit_log.csv",
            mime="text/csv",
        )

        st.divider()
        st.markdown("#### **Field Treatments Applied (SQL Table: `treatments_applied`)**")
        treatments = database.get_recent_treatments(limit=30)
        if treatments:
            st.dataframe(pd.DataFrame(treatments), use_container_width=True, hide_index=True)
        else:
            st.info("No treatment actions recorded yet.")
    else:
        st.info("No prediction audits found in database.")


# ==============================================================================
# TAB 3: SQL Field Analytics
# ==============================================================================
with tab_analytics:
    st.subheader("📊 SQL Aggregate Analytics & Crop Health Metrics")
    st.caption("Real-time aggregate data computed via SQL `GROUP BY`, `COUNT()`, and `AVG()` queries.")

    analytics = database.get_sql_analytics()

    # Top KPI cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    total_inspections = analytics["total_scans"]
    kpi1.metric("Total Leaf Audits", total_inspections)

    health_dict = {h["condition"]: h["count"] for h in analytics["health_ratio"]}
    healthy_cnt = health_dict.get("Healthy", 0)
    diseased_cnt = health_dict.get("Diseased", 0)
    healthy_pct = (healthy_cnt / total_inspections * 100) if total_inspections > 0 else 0
    kpi2.metric("Healthy Foliage", f"{healthy_cnt} ({healthy_pct:.1f}%)")
    kpi3.metric("Diseased Outbreaks", f"{diseased_cnt} ({100 - healthy_pct:.1f}%)")

    severe_cnt = sum(s["count"] for s in analytics["severity_stats"] if s["severity"] in ("Severe", "High"))
    kpi4.metric("High/Severe Alerts", severe_cnt)

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### **Top Detected Pathologies**")
        if analytics["top_diseases"]:
            df_top = pd.DataFrame(analytics["top_diseases"])
            st.bar_chart(df_top.set_index("label")["detections"], color="#c62828")
        else:
            st.info("No disease data to plot.")

    with chart_col2:
        st.markdown("#### **Audits by Crop Species**")
        if analytics["crop_stats"]:
            df_crop = pd.DataFrame(analytics["crop_stats"])
            st.bar_chart(df_crop.set_index("crop")[["total_inspections", "diseased_count"]], color=["#2e7d32", "#e65100"])
        else:
            st.info("No crop stats available.")

    st.markdown("#### **Severity Distribution Table**")
    if analytics["severity_stats"]:
        st.table(pd.DataFrame(analytics["severity_stats"]))


# ==============================================================================
# TAB 4: Agronomic Knowledge Base
# ==============================================================================
with tab_kb:
    st.subheader("📚 Agronomic Disease Knowledge Base (SQL Table: `diseases`)")
    st.caption("All 38 crop disease and healthy states stored with treatments, symptoms, and prevention rules.")

    crops_list = ["All"] + sorted(list({d["crop"] for d in database.get_all_diseases()}))
    selected_crop_filter = st.selectbox("Filter Knowledge Base by Crop:", crops_list)

    diseases_records = database.get_all_diseases(crop_filter=selected_crop_filter)

    st.write(f"Showing **{len(diseases_records)}** disease entries:")

    for d in diseases_records:
        with st.expander(f"{'✅' if d['is_healthy'] else '🛑'} {d['crop']} - {d['disease_name']} ({d['severity']} Severity)"):
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown(f"**Pathogen Type:** `{d['pathogen_type']}`")
                st.markdown(f"**Severity Level:** `{d['severity']}`")
                st.markdown(f"**Symptoms:** {d['symptoms']}")
            with c2:
                st.markdown(f"**💊 Chemical Treatment:** {d['chemical_treatment']}")
                st.markdown(f"**🌿 Organic / Biological:** {d['organic_treatment']}")
                st.markdown(f"**🛡️ Cultural Prevention:** {d['prevention']}")


# ==============================================================================
# TAB 5: Interactive SQL Query Console
# ==============================================================================
with tab_sql:
    st.subheader("💻 Interactive SQL Query Console")
    st.caption("Write and execute live SQL queries against `plant_crop.db` directly in your browser.")

    presets = {
        "Select a preset query...": "",
        "1. Most Frequent Plant Diseases": """SELECT 
    d.crop, 
    d.disease_name, 
    d.severity,
    COUNT(p.id) as detection_count, 
    ROUND(AVG(p.confidence) * 100, 2) as avg_confidence_pct
FROM predictions p
JOIN diseases d ON p.predicted_class_key = d.class_key
WHERE d.is_healthy = 0
GROUP BY d.crop, d.disease_name
ORDER BY detection_count DESC;""",
        "2. Farm Plot Outbreak Breakdown": """SELECT 
    f.field_name,
    f.farmer_name,
    f.crop_planted,
    COUNT(p.id) as total_scans,
    SUM(CASE WHEN d.is_healthy = 0 THEN 1 ELSE 0 END) as diseased_scans
FROM fields f
LEFT JOIN predictions p ON f.id = p.field_id
LEFT JOIN diseases d ON p.predicted_class_key = d.class_key
GROUP BY f.id
ORDER BY diseased_scans DESC;""",
        "3. High Severity Outbreaks Requiring Immediate Action": """SELECT 
    p.id,
    p.timestamp,
    f.field_name,
    d.crop,
    d.disease_name,
    d.chemical_treatment
FROM predictions p
JOIN diseases d ON p.predicted_class_key = d.class_key
LEFT JOIN fields f ON p.field_id = f.id
WHERE d.severity IN ('Severe', 'High')
ORDER BY p.timestamp DESC;""",
        "4. Healthy vs Diseased Summary by Crop": """SELECT 
    d.crop,
    SUM(CASE WHEN d.is_healthy = 1 THEN 1 ELSE 0 END) as healthy_leaves,
    SUM(CASE WHEN d.is_healthy = 0 THEN 1 ELSE 0 END) as diseased_leaves,
    COUNT(*) as total_inspected
FROM predictions p
JOIN diseases d ON p.predicted_class_key = d.class_key
GROUP BY d.crop
ORDER BY total_inspected DESC;""",
        "5. Inspect All Relational Tables in Database": """SELECT 
    name as table_name, 
    type 
FROM sqlite_master 
WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
ORDER BY name;""",
    }

    chosen_preset = st.selectbox("Preset SQL Queries:", list(presets.keys()))
    initial_sql = presets[chosen_preset] if presets[chosen_preset] else "SELECT * FROM predictions LIMIT 10;"

    sql_input = st.text_area("SQL Query Input:", value=initial_sql, height=140)

    if st.button("▶️ Execute SQL Query", type="primary"):
        start_t = time.perf_counter()
        cols, rows, err = database.execute_custom_sql(sql_input)
        elapsed = (time.perf_counter() - start_t) * 1000

        if err:
            st.error(f"❌ SQL Execution Error:\n\n`{err}`")
        else:
            st.success(f"Query returned **{len(rows)}** rows in **{elapsed:.2f} ms**")
            if rows:
                df_res = pd.DataFrame(rows)
                st.dataframe(df_res, use_container_width=True)

                num_cols = df_res.select_dtypes(include=["number"]).columns.tolist()
                str_cols = df_res.select_dtypes(include=["object"]).columns.tolist()
                if len(num_cols) >= 1 and len(str_cols) >= 1:
                    with st.expander("📈 Auto-generated Data Visualization"):
                        st.bar_chart(df_res.set_index(str_cols[0])[num_cols[0]])
            else:
                st.info("Query executed successfully. (0 rows returned)")


# ==============================================================================
# TAB 6: Farm & Field Registry
# ==============================================================================
with tab_fields:
    st.subheader("🌾 Farm & Field Registry (SQL Table: `fields`)")
    st.caption("Manage registered agricultural plots and associate inspections with specific growers.")

    col_list, col_add = st.columns([3, 2], gap="large")

    with col_list:
        st.markdown("#### **Current Registered Plots**")
        all_fields = database.get_all_fields()
        if all_fields:
            df_fields = pd.DataFrame(all_fields)
            st.dataframe(
                df_fields[["id", "field_name", "farmer_name", "location", "crop_planted", "acreage", "soil_type"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No fields registered.")

    with col_add:
        st.markdown("#### **➕ Register New Plot**")
        with st.form("new_field_form"):
            f_name = st.text_input("Field / Plot Name:", placeholder="e.g. South Vineyard Block C")
            f_farmer = st.text_input("Farmer Name:", placeholder="e.g. Ramesh Deshmukh")
            f_loc = st.text_input("Location / Region:", placeholder="e.g. Baramati, MH")
            f_crop = st.selectbox("Crop Planted:", [
                "Apple", "Blueberry", "Cherry", "Corn (Maize)", "Grape", "Orange",
                "Peach", "Pepper, Bell", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato"
            ])
            f_acre = st.number_input("Acreage:", min_value=0.1, max_value=500.0, value=2.5, step=0.5)
            f_soil = st.selectbox("Soil Type:", ["Black Soil", "Red Sandy Loam", "Clay Loam", "Alluvial Soil", "Hydroponic / Soil-less"])

            submitted = st.form_submit_button("💾 Save Field to SQL Database")
            if submitted:
                if not f_name or not f_farmer:
                    st.warning("Please provide both Field Name and Farmer Name.")
                else:
                    try:
                        new_id = database.add_field(f_name, f_farmer, f_loc, f_crop, f_acre, f_soil)
                        st.success(f"Registered new plot **{f_name}** with ID `#{new_id}`!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to register field: {e}")
