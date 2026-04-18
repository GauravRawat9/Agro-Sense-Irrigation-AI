"""
app.py — Irrigation Need Predictor
Requires in same folder:
  catboost_irrigation_model.cbm
  label_encoder.pkl
  model_meta.json

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
from catboost import CatBoostClassifier, Pool

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgroSense · Irrigation AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# GLOBAL CSS — earthy agri-tech dark theme
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500&family=DM+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0d1208 !important;
    color: #e8e0cc !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0; z-index: 0;
    background:
        radial-gradient(ellipse 80% 50% at 10% 20%, rgba(74,107,30,0.18) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 80%, rgba(180,120,20,0.12) 0%, transparent 55%),
        radial-gradient(ellipse 40% 60% at 50% 50%, rgba(20,40,10,0.4) 0%, transparent 70%);
    pointer-events: none;
}

[data-testid="stMain"] { position: relative; z-index: 1; }

#MainMenu, footer, header, [data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0d1208; }
::-webkit-scrollbar-thumb { background: #4a6b1e; border-radius: 3px; }

[data-testid="stMainBlockContainer"] {
    max-width: 1280px !important;
    padding: 0 2rem 4rem !important;
}

h1, h2, h3 { font-family: 'Playfair Display', serif !important; }

/* ── Sliders ── */
[data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, #4a6b1e, #8fb83a) !important;
}
[data-testid="stSlider"] [role="slider"] {
    background: #8fb83a !important;
    border: 3px solid #0d1208 !important;
    box-shadow: 0 0 12px rgba(143,184,58,0.6) !important;
}
[data-testid="stSlider"] label {
    color: #b5c99a !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

/* ── Selectboxes ── */
[data-testid="stSelectbox"] label {
    color: #b5c99a !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stSelectbox"] > div > div {
    background: #1a2410 !important;
    border: 1px solid #3a5218 !important;
    border-radius: 8px !important;
    color: #e8e0cc !important;
}
[data-testid="stSelectbox"] > div > div:hover {
    border-color: #8fb83a !important;
    box-shadow: 0 0 0 2px rgba(143,184,58,0.2) !important;
}
[data-testid="stSelectbox"] svg { color: #8fb83a !important; }

/* ── Buttons ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #4a6b1e 0%, #8fb83a 100%) !important;
    color: #0d1208 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    border: none !important;
    border-radius: 50px !important;
    padding: 0.75rem 2.5rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 24px rgba(143,184,58,0.3) !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(143,184,58,0.5) !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] [role="tablist"] {
    background: #111a0a !important;
    border-radius: 50px !important;
    padding: 4px !important;
    border: 1px solid #2a3a14 !important;
    gap: 4px !important;
}
[data-testid="stTabs"] [role="tab"] {
    border-radius: 50px !important;
    color: #7a9a4a !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.5rem !important;
    border: none !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #4a6b1e, #8fb83a) !important;
    color: #0d1208 !important;
    font-weight: 700 !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #1a2410 !important;
    border: 2px dashed #3a5218 !important;
    border-radius: 12px !important;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] > button {
    background: #1a2410 !important;
    color: #8fb83a !important;
    border: 1px solid #4a6b1e !important;
    border-radius: 50px !important;
    font-weight: 600 !important;
    transition: all 0.25s !important;
}
[data-testid="stDownloadButton"] > button:hover {
    background: #2a3a14 !important;
    border-color: #8fb83a !important;
}

hr { border-color: #2a3a14 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    meta = json.load(open("model_meta.json"))
    model = CatBoostClassifier()
    model.load_model("catboost_irrigation_model.cbm")
    with open("label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return model, le, meta

model, le, meta = load_artifacts()

FEATURE_COLS = meta["feature_cols"]
CAT_COLS     = meta["cat_cols"]
CLASS_NAMES  = meta["class_names"]


# ─────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Evaporation_Index"] = (
        0.4 * df["Temperature_C"] + 0.3 * df["Sunlight_Hours"] +
        0.2 * df["Wind_Speed_kmh"] - 0.3 * df["Humidity"]
    )
    df["Effective_Water"] = (
        df["Rainfall_mm"] + df["Soil_Moisture"] + df["Previous_Irrigation_mm"]
    )
    df["Water_Deficit"] = df["Evaporation_Index"] - df["Effective_Water"]
    df["Heat_Index"]    = df["Temperature_C"] * (1 - df["Humidity"] / 100)
    df["Field_Impact"]  = df["Field_Area_hectare"] * df["Evaporation_Index"]
    return df


# ─────────────────────────────────────────────────────────────
# KNOWN CATEGORIES
# ─────────────────────────────────────────────────────────────
KNOWN_CATS = {
    "Soil_Type":         ["Clay", "Loamy", "Sandy", "Silt"],
    "Crop_Type":         ["Cotton", "Maize", "Potato", "Rice", "Sugarcane", "Wheat"],
    "Crop_Growth_Stage": ["Flowering", "Harvest", "Sowing", "Vegetative"],
    "Season":            ["Kharif", "Rabi", "Zaid"],
    "Irrigation_Type":   ["Canal", "Drip", "Rainfed", "Sprinkler"],
    "Water_Source":      ["Groundwater", "Rainwater", "Reservoir", "River"],
    "Mulching_Used":     ["No", "Yes"],
    "Region":            ["Central", "East", "North", "South", "West"],
}

# (min, max, default, step, unit_label)
SLIDER_CFG = {
    "Temperature_C":           (0.0,  55.0,  28.0,  0.5,  "°C"),
    "Humidity":                (0.0,  100.0, 65.0,  1.0,  "%"),
    "Rainfall_mm":             (0.0,  400.0, 20.0,  1.0,  "mm"),
    "Sunlight_Hours":          (0.0,  16.0,  8.0,   0.5,  "hrs"),
    "Wind_Speed_kmh":          (0.0,  120.0, 15.0,  0.5,  "km/h"),
    "Soil_pH":                 (4.0,  9.0,   6.5,   0.1,  ""),
    "Soil_Moisture":           (0.0,  100.0, 35.0,  1.0,  "%"),
    "Organic_Carbon":          (0.0,  10.0,  1.5,   0.05, "%"),
    "Electrical_Conductivity": (0.0,  5.0,   0.5,   0.05, "dS/m"),
    "Field_Area_hectare":      (0.1,  500.0, 5.0,   0.5,  "ha"),
    "Previous_Irrigation_mm":  (0.0,  200.0, 10.0,  1.0,  "mm"),
}

RESULT_CFG = {
    "High":   {"emoji": "🔴", "color": "#e05252", "bg": "#2d1010",
               "msg": "Immediate irrigation required. Crop stress risk is high."},
    "Medium": {"emoji": "🟡", "color": "#d4a017", "bg": "#2d2510",
               "msg": "Schedule irrigation within 1–2 days."},
    "Low":    {"emoji": "🟢", "color": "#6abf4b", "bg": "#102a10",
               "msg": "Soil moisture is adequate. No immediate action needed."},
}


# ─────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────
def section_header(icon, title, subtitle=""):
    st.markdown(f"""
    <div style="margin:2rem 0 1.2rem;display:flex;align-items:center;gap:.75rem;">
        <div style="width:38px;height:38px;border-radius:10px;
                    background:linear-gradient(135deg,#2d3d1a,#4a6b1e);
                    display:flex;align-items:center;justify-content:center;
                    font-size:1.1rem;flex-shrink:0;border:1px solid #3a5218;">
            {icon}
        </div>
        <div>
            <p style="font-family:'Playfair Display',serif;font-size:1.15rem;
                      font-weight:700;color:#c8d88a;margin:0;">{title}</p>
            {"<p style='font-size:.78rem;color:#6a8a3a;margin:0;'>" + subtitle + "</p>" if subtitle else ""}
        </div>
    </div>
    """, unsafe_allow_html=True)


def card(content_fn):
    st.markdown("""
    <div style="background:linear-gradient(145deg,#141f0a,#1a2810);
                border:1px solid #2a3a14;border-radius:16px;
                padding:1.5rem 1.5rem .5rem;margin-bottom:1.5rem;
                box-shadow:0 4px 32px rgba(0,0,0,.4);">
    """, unsafe_allow_html=True)
    content_fn()
    st.markdown("</div>", unsafe_allow_html=True)


def sl(key):
    cfg = SLIDER_CFG[key]
    nice = key.replace("_", " ").title()
    label = f"{nice}  ({cfg[4]})" if cfg[4] else nice
    return st.slider(label, cfg[0], cfg[1], cfg[2], cfg[3], key=key)


# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:3rem 0 2rem;text-align:center;position:relative;">
    <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);
                width:340px;height:340px;border-radius:50%;
                background:radial-gradient(circle,rgba(74,107,30,.15) 0%,transparent 70%);
                pointer-events:none;"></div>
    <p style="font-family:'DM Mono',monospace;font-size:.75rem;letter-spacing:.3em;
              color:#8fb83a;text-transform:uppercase;margin-bottom:.75rem;">
        AI-Powered Precision Agriculture
    </p>
    <h1 style="font-family:'Playfair Display',serif;font-size:clamp(2.4rem,5vw,4rem);
               font-weight:900;line-height:1.05;
               background:linear-gradient(135deg,#c8d88a 0%,#8fb83a 40%,#4a6b1e 100%);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               background-clip:text;margin-bottom:1rem;">
        AgroSense<br>Irrigation AI
    </h1>
    <p style="font-family:'DM Sans',sans-serif;font-size:1.05rem;color:#7a9a5a;
              max-width:520px;margin:0 auto;line-height:1.6;">
        Enter your field conditions below. Our CatBoost model analyses
        <strong style="color:#e8e0cc;">19 parameters</strong> to predict whether
        your crop needs <strong style="color:#e05252;">High</strong>,
        <strong style="color:#d4a017;">Medium</strong>, or
        <strong style="color:#6abf4b;">Low</strong> irrigation.
    </p>
</div>
<div style="display:flex;align-items:center;gap:1rem;margin:0 0 2.5rem;">
    <div style="flex:1;height:1px;background:linear-gradient(90deg,transparent,#3a5218);"></div>
    <span style="color:#4a6b1e;font-size:1.2rem;">✦</span>
    <div style="flex:1;height:1px;background:linear-gradient(90deg,#3a5218,transparent);"></div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🌱  Single Field Analysis", "📊  Batch CSV Prediction"])


# ═══════════════════════════════════════════════════════════════
# TAB 1 — SINGLE PREDICTION
# ═══════════════════════════════════════════════════════════════
with tab1:

    # ── Section 1: Climate ────────────────────────────────────
    section_header("🌡️", "Climate Conditions", "Atmospheric measurements for today")
    st.markdown("""<div style="background:linear-gradient(145deg,#141f0a,#1a2810);
        border:1px solid #2a3a14;border-radius:16px;padding:1.5rem 1.5rem .5rem;
        margin-bottom:1.5rem;box-shadow:0 4px 32px rgba(0,0,0,.4);">""",
        unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:  Temperature_C  = sl("Temperature_C")
    with c2:  Humidity       = sl("Humidity")
    with c3:  Rainfall_mm    = sl("Rainfall_mm")
    c4, c5, _ = st.columns(3)
    with c4:  Sunlight_Hours = sl("Sunlight_Hours")
    with c5:  Wind_Speed_kmh = sl("Wind_Speed_kmh")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 2: Soil ───────────────────────────────────────
    section_header("🪨", "Soil Properties", "Lab & sensor measurements")
    st.markdown("""<div style="background:linear-gradient(145deg,#141f0a,#1a2810);
        border:1px solid #2a3a14;border-radius:16px;padding:1.5rem 1.5rem .5rem;
        margin-bottom:1.5rem;box-shadow:0 4px 32px rgba(0,0,0,.4);">""",
        unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        Soil_Type      = st.selectbox("Soil Type", KNOWN_CATS["Soil_Type"])
        Soil_pH        = sl("Soil_pH")
    with c2:
        Soil_Moisture  = sl("Soil_Moisture")
        Organic_Carbon = sl("Organic_Carbon")
    with c3:
        Electrical_Conductivity = sl("Electrical_Conductivity")
        Mulching_Used  = st.selectbox("Mulching Used", KNOWN_CATS["Mulching_Used"])
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 3: Crop ───────────────────────────────────────
    section_header("🌾", "Crop Information", "What you're growing and its current stage")
    st.markdown("""<div style="background:linear-gradient(145deg,#141f0a,#1a2810);
        border:1px solid #2a3a14;border-radius:16px;padding:1.5rem 1.5rem .5rem;
        margin-bottom:1.5rem;box-shadow:0 4px 32px rgba(0,0,0,.4);">""",
        unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:  Crop_Type         = st.selectbox("Crop Type",     KNOWN_CATS["Crop_Type"])
    with c2:  Crop_Growth_Stage = st.selectbox("Growth Stage",  KNOWN_CATS["Crop_Growth_Stage"])
    with c3:  Season            = st.selectbox("Season",        KNOWN_CATS["Season"])
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 4: Irrigation & Field ────────────────────────
    section_header("💧", "Irrigation & Field Details", "Infrastructure and history")
    st.markdown("""<div style="background:linear-gradient(145deg,#141f0a,#1a2810);
        border:1px solid #2a3a14;border-radius:16px;padding:1.5rem 1.5rem .5rem;
        margin-bottom:1.5rem;box-shadow:0 4px 32px rgba(0,0,0,.4);">""",
        unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        Irrigation_Type = st.selectbox("Irrigation Type", KNOWN_CATS["Irrigation_Type"])
        Water_Source    = st.selectbox("Water Source",    KNOWN_CATS["Water_Source"])
    with c2:
        Field_Area_hectare     = sl("Field_Area_hectare")
        Previous_Irrigation_mm = sl("Previous_Irrigation_mm")
    with c3:
        Region = st.selectbox("Region", KNOWN_CATS["Region"])
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Predict button ────────────────────────────────────────
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    _, bcenter, _ = st.columns([1, 2, 1])
    with bcenter:
        predict_btn = st.button("🔍  Analyse Field & Predict", use_container_width=True)

    # ── Result ────────────────────────────────────────────────
    if predict_btn:
        raw = pd.DataFrame([{
            "Soil_Type": Soil_Type, "Soil_pH": Soil_pH,
            "Soil_Moisture": Soil_Moisture, "Organic_Carbon": Organic_Carbon,
            "Electrical_Conductivity": Electrical_Conductivity,
            "Temperature_C": Temperature_C, "Humidity": Humidity,
            "Rainfall_mm": Rainfall_mm, "Sunlight_Hours": Sunlight_Hours,
            "Wind_Speed_kmh": Wind_Speed_kmh, "Crop_Type": Crop_Type,
            "Crop_Growth_Stage": Crop_Growth_Stage, "Season": Season,
            "Irrigation_Type": Irrigation_Type, "Water_Source": Water_Source,
            "Field_Area_hectare": Field_Area_hectare, "Mulching_Used": Mulching_Used,
            "Previous_Irrigation_mm": Previous_Irrigation_mm, "Region": Region,
        }])

        feat = add_features(raw)[FEATURE_COLS]
        pool = Pool(feat, cat_features=CAT_COLS)

        pred_enc   = int(model.predict(pool).flatten()[0])
        pred_label = le.inverse_transform([pred_enc])[0]
        probs      = model.predict_proba(pool)[0]
        rc         = RESULT_CFG.get(pred_label, RESULT_CFG["Medium"])

        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

        # Big result banner
        st.markdown(f"""
        <div style="background:linear-gradient(145deg,{rc['bg']},#141f0a);
                    border:2px solid {rc['color']}44;border-radius:20px;
                    padding:2.5rem;text-align:center;
                    box-shadow:0 0 60px {rc['color']}22,0 8px 40px rgba(0,0,0,.5);
                    position:relative;overflow:hidden;margin-bottom:1.5rem;">
            <div style="position:absolute;top:-40px;right:-40px;width:180px;height:180px;
                        border-radius:50%;
                        background:radial-gradient(circle,{rc['color']}18,transparent 70%);"></div>
            <p style="font-family:'DM Mono',monospace;font-size:.75rem;letter-spacing:.3em;
                      color:{rc['color']}aa;text-transform:uppercase;margin-bottom:.8rem;">
                Prediction Result
            </p>
            <div style="font-size:3.5rem;margin-bottom:.5rem;">{rc['emoji']}</div>
            <h2 style="font-family:'Playfair Display',serif;font-size:2.8rem;font-weight:900;
                       color:{rc['color']};margin-bottom:.5rem;
                       text-shadow:0 0 40px {rc['color']}66;">
                {pred_label} Irrigation Need
            </h2>
            <p style="color:{rc['color']}bb;font-size:1.05rem;">{rc['msg']}</p>
        </div>
        """, unsafe_allow_html=True)

        # Probability cards
        st.markdown("""<p style="font-family:'DM Mono',monospace;font-size:.72rem;
            letter-spacing:.25em;color:#6a8a3a;text-transform:uppercase;
            margin-bottom:1rem;">Class Confidence</p>""", unsafe_allow_html=True)

        pcols = st.columns(len(CLASS_NAMES))
        for i, (cls, prob) in enumerate(zip(CLASS_NAMES, probs)):
            r = RESULT_CFG.get(cls, RESULT_CFG["Medium"])
            highlight = cls == pred_label
            with pcols[i]:
                st.markdown(f"""
                <div style="background:{'linear-gradient(145deg,'+r['bg']+',#141f0a)'
                            if highlight else '#141f0a'};
                            border:{'2px solid '+r['color']+'88'
                            if highlight else '1px solid #2a3a14'};
                            border-radius:14px;padding:1.2rem;text-align:center;
                            {'box-shadow:0 0 24px '+r['color']+'33;' if highlight else ''}">
                    <div style="font-size:1.8rem;margin-bottom:.4rem;">{r['emoji']}</div>
                    <p style="font-family:'Playfair Display',serif;color:{r['color']};
                              font-size:1.1rem;font-weight:700;margin:0 0 .6rem;">{cls}</p>
                    <div style="background:#0d1208;border-radius:50px;height:8px;
                                overflow:hidden;margin-bottom:.5rem;">
                        <div style="width:{prob*100:.1f}%;
                                    background:linear-gradient(90deg,{r['color']}88,{r['color']});
                                    height:100%;border-radius:50px;"></div>
                    </div>
                    <p style="font-family:'DM Mono',monospace;color:{r['color']};
                              font-size:1.2rem;font-weight:500;margin:0;">
                        {prob*100:.1f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)

        # Derived feature insight strip
        ei = 0.4*Temperature_C + 0.3*Sunlight_Hours + 0.2*Wind_Speed_kmh - 0.3*Humidity
        ew = Rainfall_mm + Soil_Moisture + Previous_Irrigation_mm
        wd = ei - ew

        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
        st.markdown("""<p style="font-family:'DM Mono',monospace;font-size:.72rem;
            letter-spacing:.25em;color:#6a8a3a;text-transform:uppercase;
            margin-bottom:.8rem;">Derived Field Indicators</p>""", unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        for col, icon, label, val, desc, highlight_red in [
            (m1, "💨", "Evaporation Index", f"{ei:.2f}",
             "Higher = more water lost to air", False),
            (m2, "💧", "Effective Water",   f"{ew:.1f} mm",
             "Rainfall + soil moisture + prev irrigation", False),
            (m3, "⚖️", "Water Deficit",     f"{wd:.2f}",
             "Positive = crop needs more water", wd > 0),
        ]:
            color = "#e05252" if highlight_red else "#8fb83a"
            with col:
                st.markdown(f"""
                <div style="background:#141f0a;border:1px solid #2a3a14;
                            border-radius:12px;padding:1rem;text-align:center;">
                    <p style="font-size:.78rem;color:#6a8a3a;font-family:'DM Mono',monospace;
                              letter-spacing:.1em;margin-bottom:.3rem;">{icon} {label}</p>
                    <p style="font-family:'Playfair Display',serif;font-size:1.6rem;
                              color:{color};font-weight:700;margin:0 0 .2rem;">{val}</p>
                    <p style="font-size:.72rem;color:#4a6a2a;margin:0;">{desc}</p>
                </div>
                """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# TAB 2 — BATCH PREDICTION
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("""
    <div style="background:linear-gradient(145deg,#141f0a,#1a2810);
                border:1px solid #2a3a14;border-radius:16px;
                padding:2rem;margin-bottom:2rem;">
        <h3 style="font-family:'Playfair Display',serif;color:#c8d88a;
                   font-size:1.5rem;margin-bottom:.5rem;">Batch Field Analysis</h3>
        <p style="color:#6a8a3a;font-size:.9rem;line-height:1.6;margin:0;">
            Upload a <code style="background:#0d1208;padding:2px 6px;border-radius:4px;
            color:#8fb83a;">.csv</code> with the same columns as training data
            (without <code style="background:#0d1208;padding:2px 6px;border-radius:4px;
            color:#8fb83a;">Irrigation_Need</code>).
            An <code style="background:#0d1208;padding:2px 6px;border-radius:4px;
            color:#8fb83a;">id</code> column is optional but preserved in output.
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("Drop your CSV here", type="csv", label_visibility="collapsed")

    if uploaded:
        df_raw = pd.read_csv(uploaded)

        s1, s2, s3 = st.columns(3)
        for col, lbl, val in [
            (s1, "📄 Total Rows",  f"{df_raw.shape[0]:,}"),
            (s2, "📐 Columns",     str(df_raw.shape[1])),
            (s3, "✅ Status",      "Ready"),
        ]:
            with col:
                st.markdown(f"""
                <div style="background:#141f0a;border:1px solid #2a3a14;
                            border-radius:12px;padding:1rem;text-align:center;
                            margin-bottom:1rem;">
                    <p style="font-size:.78rem;color:#6a8a3a;font-family:'DM Mono',monospace;
                              letter-spacing:.1em;margin-bottom:.3rem;">{lbl}</p>
                    <p style="font-family:'Playfair Display',serif;font-size:1.5rem;
                              color:#8fb83a;font-weight:700;margin:0;">{val}</p>
                </div>
                """, unsafe_allow_html=True)

        with st.expander("👁️  Preview uploaded data"):
            st.dataframe(df_raw.head(10), use_container_width=True)

        _, bcenter, _ = st.columns([1, 2, 1])
        with bcenter:
            run_batch = st.button("🚀  Run Batch Prediction", use_container_width=True)

        if run_batch:
            with st.spinner("Analysing all rows…"):
                df_feat   = add_features(df_raw)
                available = [c for c in FEATURE_COLS if c in df_feat.columns]
                missing   = [c for c in FEATURE_COLS if c not in df_feat.columns]
                if missing:
                    st.warning(f"⚠️ Missing columns: {missing}")

                pool_b    = Pool(df_feat[available],
                                 cat_features=[c for c in CAT_COLS if c in available])
                preds_enc = model.predict(pool_b).flatten().astype(int)
                preds_lbl = le.inverse_transform(preds_enc)

            result = df_raw.copy()
            result["Irrigation_Need"] = preds_lbl

            st.markdown(f"""
            <div style="background:linear-gradient(145deg,#102a10,#141f0a);
                        border:1px solid #4a6b1e44;border-radius:14px;
                        padding:1.2rem;text-align:center;margin:1rem 0;
                        box-shadow:0 0 30px rgba(143,184,58,.1);">
                <p style="color:#8fb83a;font-family:'Playfair Display',serif;
                          font-size:1.4rem;font-weight:700;margin:0;">
                    ✅ {len(preds_lbl):,} predictions completed
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Distribution
            vc    = pd.Series(preds_lbl).value_counts()
            total = len(preds_lbl)

            st.markdown("""<p style="font-family:'DM Mono',monospace;font-size:.72rem;
                letter-spacing:.25em;color:#6a8a3a;text-transform:uppercase;
                margin:.5rem 0 1rem;">Prediction Distribution</p>""",
                unsafe_allow_html=True)

            dcols = st.columns(len(vc))
            for i, (lbl, count) in enumerate(vc.items()):
                r   = RESULT_CFG.get(lbl, RESULT_CFG["Medium"])
                pct = count / total * 100
                with dcols[i]:
                    st.markdown(f"""
                    <div style="background:{r['bg']};border:1px solid {r['color']}44;
                                border-radius:14px;padding:1.2rem;text-align:center;
                                margin-bottom:1rem;">
                        <div style="font-size:2rem;margin-bottom:.4rem;">{r['emoji']}</div>
                        <p style="font-family:'Playfair Display',serif;color:{r['color']};
                                  font-size:1.1rem;font-weight:700;margin:0 0 .4rem;">{lbl}</p>
                        <p style="font-family:'DM Mono',monospace;color:{r['color']};
                                  font-size:1.4rem;font-weight:500;margin:0 0 .3rem;">
                            {count:,}
                        </p>
                        <p style="font-size:.8rem;color:{r['color']}88;margin:0;">
                            {pct:.1f}% of total
                        </p>
                        <div style="background:#0d1208;border-radius:50px;
                                    height:6px;margin-top:.8rem;overflow:hidden;">
                            <div style="width:{pct:.1f}%;background:{r['color']};
                                        height:100%;border-radius:50px;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            out_cols = (["id", "Irrigation_Need"] if "id" in result.columns
                        else ["Irrigation_Need"])
            st.dataframe(result[out_cols].head(20), use_container_width=True)

            _, bcenter2, _ = st.columns([1, 2, 1])
            with bcenter2:
                st.download_button(
                    "⬇️  Download Predictions CSV",
                    data=result[out_cols].to_csv(index=False).encode(),
                    file_name="irrigation_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:4rem;padding:2rem;border-top:1px solid #2a3a14;text-align:center;">
    <p style="font-family:'DM Mono',monospace;font-size:.72rem;letter-spacing:.2em;
              color:#3a5a1a;text-transform:uppercase;">
        AgroSense · Powered by CatBoost · Built with Streamlit
    </p>
</div>
""", unsafe_allow_html=True)