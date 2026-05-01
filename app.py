import matplotlib.pyplot as plt
import streamlit as st

from model import ensure_model_and_data
from utils import (
    estimate_profit,
    get_most_profitable_crop,
    get_top_3_predictions,
    soil_health_suggestions,
)


st.set_page_config(page_title="AI Smart Agriculture Advisor", layout="centered")

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"


CROP_OPTIMAL_RANGES = {
    "rice": {"N": (70, 140), "P": (35, 90), "K": (35, 80), "temperature": (22, 34), "rainfall": (150, 320)},
    "maize": {"N": (50, 110), "P": (30, 70), "K": (20, 55), "temperature": (18, 32), "rainfall": (60, 160)},
    "wheat": {"N": (40, 90), "P": (20, 60), "K": (20, 55), "temperature": (10, 25), "rainfall": (40, 120)},
    "sugarcane": {
        "N": (90, 180),
        "P": (40, 90),
        "K": (60, 130),
        "temperature": (22, 38),
        "rainfall": (120, 280),
    },
    "cotton": {"N": (55, 120), "P": (25, 60), "K": (25, 70), "temperature": (21, 35), "rainfall": (50, 130)},
    "gram": {"N": (20, 65), "P": (25, 60), "K": (15, 45), "temperature": (15, 30), "rainfall": (30, 90)},
}


def value_alignment_score(value, min_v, max_v):
    mid = (min_v + max_v) / 2
    half = max((max_v - min_v) / 2, 1e-6)
    deviation = abs(value - mid) / half
    score = max(0.0, 1.0 - 0.45 * deviation)
    return min(1.0, score)


def get_suitability_score(crop_name, inputs):
    ranges = CROP_OPTIMAL_RANGES.get(crop_name, CROP_OPTIMAL_RANGES["rice"])
    nutrient_avg = (
        value_alignment_score(inputs["N"], *ranges["N"])
        + value_alignment_score(inputs["P"], *ranges["P"])
        + value_alignment_score(inputs["K"], *ranges["K"])
    ) / 3
    rainfall_score = value_alignment_score(inputs["rainfall"], *ranges["rainfall"])
    temperature_score = value_alignment_score(inputs["temperature"], *ranges["temperature"])
    weighted = 0.4 * nutrient_avg + 0.35 * rainfall_score + 0.25 * temperature_score
    return int(round(max(0.0, min(1.0, weighted)) * 100))


def get_risk_level(inputs):
    risk_points = 0
    if inputs["temperature"] < 12 or inputs["temperature"] > 38:
        risk_points += 2
    elif inputs["temperature"] < 16 or inputs["temperature"] > 34:
        risk_points += 1

    if inputs["rainfall"] < 45:
        risk_points += 2
    elif inputs["rainfall"] < 80:
        risk_points += 1

    if risk_points >= 3:
        return "High", "#E53935"
    if risk_points >= 1:
        return "Medium", "#F9A825"
    return "Low", "#2E7D32"


def get_soil_health_report(inputs):
    reasons = []
    score = 0

    if inputs["N"] < 50:
        reasons.append("Low nitrogen detected.")
    else:
        score += 1
    if 6.0 <= inputs["pH"] <= 7.5:
        score += 1
    elif inputs["pH"] < 6.0:
        reasons.append("Soil is acidic (low pH).")
    else:
        reasons.append("Soil is alkaline (high pH).")
    if inputs["K"] < 25:
        reasons.append("Potassium is on the lower side.")
    else:
        score += 1

    if score == 3:
        quality, color = "Good", "#2E7D32"
    elif score == 2:
        quality, color = "Moderate", "#F9A825"
    else:
        quality, color = "Poor", "#E53935"

    if not reasons:
        reasons.append("Nutrients and pH are well balanced for healthy growth.")

    return quality, color, reasons


def get_ai_explanation(best_crop, inputs):
    snippets = []
    if inputs["rainfall"] >= 140:
        snippets.append("high rainfall")
    elif inputs["rainfall"] <= 70:
        snippets.append("lower rainfall")

    if inputs["humidity"] >= 70:
        snippets.append("high humidity")
    elif inputs["humidity"] <= 45:
        snippets.append("drier humidity")

    if 6.0 <= inputs["pH"] <= 7.5:
        snippets.append("balanced soil pH")
    elif inputs["pH"] < 6.0:
        snippets.append("acidic soil pH")
    else:
        snippets.append("alkaline soil pH")

    if inputs["N"] >= 70 and inputs["P"] >= 35 and inputs["K"] >= 35:
        snippets.append("strong nutrient availability")
    elif inputs["N"] < 50:
        snippets.append("limited nitrogen")

    key_factors = ", ".join(snippets[:3]) if snippets else "current soil and climate profile"
    return f"{best_crop.title()} is recommended because {key_factors} are suitable for its growth conditions."


def ai_chat_response(query):
    q = query.lower().strip()
    if not q:
        return "Please ask a crop or soil question."
    if "dry" in q or "low rainfall" in q:
        return "For dry soil conditions, consider gram or cotton. These crops generally perform better with lower rainfall."
    if "soil" in q and ("improve" in q or "health" in q):
        return "Improve soil health by adding compost, balancing NPK, and correcting pH using lime (acidic soil) or gypsum (alkaline soil)."
    if "ph" in q:
        return "Ideal soil pH for many crops is around 6.0 to 7.5. Adjust with lime for low pH and gypsum for high pH."
    if "best crop" in q:
        return "The best crop depends on rainfall, temperature, nutrients, and pH. Use the prediction panel for location-specific guidance."
    if "fertilizer" in q or "nitrogen" in q:
        return "If nitrogen is low, apply nitrogen-rich fertilizer like urea or organic compost in split doses."
    return "Focus on balanced NPK, suitable pH, and water management. Share your rainfall, temperature, and soil values for precise guidance."


st.markdown(
    """
<style>
    html, body, #root {
        width: 100%;
        min-height: 100%;
        height: 100%;
        overflow-x: hidden;
        background: linear-gradient(180deg, #f6f8fc 0%, #eef3fa 100%);
    }
    :root {
        --primary: #0f172a;
        --secondary: #0b7a3f;
        --text: #0f172a;
        --muted: #475569;
        --card-bg: #ffffff;
        --card-border: #e7edf6;
        --card-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
    }
    .stApp {
        min-height: 100vh;
        background: linear-gradient(180deg, #f6f8fc 0%, #eef3fa 100%);
        overflow-x: hidden;
        color: var(--text);
    }
    [data-testid="stAppViewContainer"] {
        min-height: 100vh;
        background: linear-gradient(180deg, #f6f8fc 0%, #eef3fa 100%) fixed;
    }
    [data-testid="stHeader"],
    [data-testid="stToolbar"] {
        background: transparent;
    }
    .theme-toggle-row {
        display: flex;
        justify-content: flex-end;
        margin-bottom: 0.35rem;
    }
    .theme-toggle-row .stButton > button {
        min-width: 140px;
        margin-top: 0;
    }
    .block-container {
        max-width: 900px;
        margin: auto;
        padding-top: 2rem;
        padding-bottom: 1.25rem;
        padding-left: 1rem;
        padding-right: 1rem;
        background: transparent;
        border: none;
        border-radius: 0;
        backdrop-filter: none;
    }
    .hero {
        text-align: center;
        padding-top: 0.2rem;
        margin-top: 0;
        margin-bottom: 0.95rem;
    }
    .hero-title {
        color: #111827;
        font-size: 2rem;
        font-weight: 800;
        margin-top: 0;
        margin-bottom: 0.35rem;
        line-height: 1.25;
        word-break: break-word;
        text-shadow: none;
    }
    .hero-subtitle {
        color: var(--muted);
        font-size: 1rem;
        margin-bottom: 0.75rem;
    }
    .stMarkdown .card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 18px;
        box-shadow: var(--card-shadow);
        padding: 1.05rem;
        margin-bottom: 0.95rem;
    }
    .section-title {
        color: #0f172a;
        font-size: 1.14rem;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }
    .input-help {
        color: var(--muted);
        font-size: 1rem;
        font-weight: 600;
        margin-bottom: 0.9rem;
    }
    .stMarkdown .crop-card {
        background: #f8fbff;
        border: 1px solid var(--card-border);
        border-radius: 16px;
        box-shadow: var(--card-shadow);
        padding: 0.95rem;
        margin-bottom: 0.75rem;
    }
    .stMarkdown .input-card {
        background: #f8fbff;
        border: 1px solid var(--card-border);
        border-radius: 16px;
        box-shadow: var(--card-shadow);
        padding: 1rem 1rem 0.75rem 1rem;
        margin-bottom: 1rem;
    }
    [data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid #e5ecf7;
        border-radius: 16px;
        padding: 0.9rem 0.9rem 0.35rem 0.9rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
    }
    [data-testid="stForm"] * {
        color: #0f172a;
    }
    .input-title {
        color: #0f172a;
        font-size: 1.05rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }
    .slider-wrap {
        margin-bottom: 0.6rem;
    }
    div[data-testid="stSlider"] {
        background: #f3f7fd;
        border: 1px solid #dde7f5;
        border-radius: 10px;
        padding: 0.45rem 0.65rem 0.35rem 0.65rem;
    }
    div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background: #c8d5ea;
    }
    div[data-testid="stSlider"] label p {
        color: #0f172a;
        font-size: 1rem;
        font-weight: 700;
    }
    div[data-testid="stSlider"] div[data-baseweb="input"] input {
        color: #0b7a3f;
        font-weight: 700;
    }
    div[data-testid="stSlider"] [role="slider"] {
        background-color: #0b7a3f !important;
    }
    div[data-baseweb="input"] input {
        background: #ffffff !important;
        color: #0f172a !important;
        border-color: #d6e1f2 !important;
    }
    div[data-baseweb="input"] {
        background: transparent !important;
    }
    .analyze-btn-wrap {
        margin: 0.9rem 0 0.9rem 0;
    }
    [data-testid="stTabs"] {
        margin-top: 0.45rem;
    }
    .analyze-btn-wrap div.stButton > button {
        font-size: 1.1rem;
        font-weight: 800;
        min-height: 3rem;
        padding: 0.88rem 1.1rem;
        border-radius: 14px;
    }
    [data-testid="stFormSubmitButton"] {
        width: 100%;
        display: flex;
        justify-content: center;
        margin: 0.35rem 0 0.85rem 0;
    }
    [data-testid="stFormSubmitButton"] > button {
        min-width: 240px;
        max-width: 320px;
        width: 100%;
        border: 1px solid rgba(11, 122, 63, 0.28);
        border-radius: 14px;
        background: linear-gradient(135deg, #0f9d58 0%, #0b7a3f 100%) !important;
        color: #ffffff !important;
        font-size: 1.08rem;
        font-weight: 800;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 8px 18px rgba(11, 122, 63, 0.25);
        opacity: 1 !important;
        cursor: pointer !important;
    }
    [data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(135deg, #11a85f 0%, #0f8f4b 100%) !important;
        box-shadow: 0 10px 22px rgba(11, 122, 63, 0.3);
        transform: translateY(-1px);
    }
    [data-testid="stFormSubmitButton"] > button:disabled {
        opacity: 1 !important;
        filter: none !important;
        color: #ffffff !important;
    }
    .emphasis {
        color: #0f9d58;
        font-size: 1.1rem;
        font-weight: 800;
    }
    div.stButton > button {
        width: 100%;
        border: 1px solid rgba(11, 122, 63, 0.2);
        border-radius: 12px;
        background: linear-gradient(135deg, #0f9d58 0%, #0b7a3f 100%);
        color: #ffffff;
        font-size: 1.02rem;
        font-weight: 700;
        padding: 0.74rem 0.95rem;
        margin-top: 0.45rem;
        margin-bottom: 0.3rem;
        box-shadow: 0 8px 18px rgba(11, 122, 63, 0.22);
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 22px rgba(11, 122, 63, 0.28);
    }
    .risk-pill {
        color: #FFFFFF;
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.92rem;
        font-weight: 700;
    }
    .footer {
        text-align: center;
        color: #64748b;
        font-weight: 600;
        margin-top: 0.8rem;
    }
    .stMarkdown p, .stMarkdown li, .stMarkdown div, label, .stTabs [role="tab"] {
        color: var(--text);
    }
    .stTabs [role="tablist"] {
        gap: 0.25rem;
    }
    .stTabs [role="tab"] {
        border-radius: 10px;
        padding: 0.45rem 0.65rem;
        background: rgba(255, 255, 255, 0.45);
        border: 1px solid #dde6f4;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff;
        border-color: #cfe0f2;
        color: #0b7a3f;
    }
    [data-testid="stTabContent"] {
        padding-top: 0.35rem;
    }
    @media (max-width: 640px) {
        .block-container {
            max-width: 100%;
            padding-top: 1.2rem;
            padding-bottom: 0.95rem;
            padding-left: 0.7rem;
            padding-right: 0.7rem;
            border-radius: 14px;
        }
        .hero-title { font-size: 1.55rem; }
        .hero-subtitle { font-size: 0.95rem; }
        .stMarkdown .card,
        .stMarkdown .crop-card,
        .stMarkdown .input-card { padding: 0.82rem; border-radius: 14px; }
        div.stButton > button { font-size: 0.98rem; padding: 0.72rem 0.9rem; }
    }
</style>
""",
    unsafe_allow_html=True,
)

if st.session_state.theme_mode == "dark":
    st.markdown(
        """
<style>
    html, body, #root {
        background: linear-gradient(145deg, #0b1220 0%, #030712 100%) !important;
    }
    :root {
        --primary: #7dd3fc;
        --secondary: #22c55e;
        --text: #e2e8f0;
        --muted: #94a3b8;
        --card-bg: rgba(15, 23, 42, 0.82);
        --card-border: rgba(148, 163, 184, 0.24);
        --card-shadow: 0 12px 28px rgba(2, 6, 23, 0.4);
    }
    .stApp {
        background: linear-gradient(145deg, #0b1220 0%, #030712 100%) !important;
        color: var(--text) !important;
    }
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(145deg, #0b1220 0%, #030712 100%) fixed !important;
    }
    .hero-title { color: #f8fafc !important; text-shadow: 0 0 14px rgba(125, 211, 252, 0.28); }
    .hero-subtitle { color: var(--muted) !important; }
    .section-title, .input-title, .group-title { color: #f1f5f9 !important; }
    .input-help, .footer { color: var(--muted) !important; }
    .stMarkdown .card,
    .stMarkdown .crop-card,
    .stMarkdown .input-card,
    [data-testid="stForm"],
    .metric-card,
    .group-card {
        background: var(--card-bg) !important;
        border-color: var(--card-border) !important;
        box-shadow: var(--card-shadow) !important;
    }
    [data-testid="stForm"] * { color: #e2e8f0 !important; }
    div[data-testid="stSlider"] {
        background: rgba(15, 23, 42, 0.92) !important;
        border: 1px solid rgba(125, 211, 252, 0.25) !important;
    }
    div[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: rgba(148, 163, 184, 0.4) !important; }
    div[data-testid="stSlider"] label p { color: #e2e8f0 !important; }
    div[data-testid="stSlider"] div[data-baseweb="input"] input { color: #86efac !important; }
    div[data-testid="stSlider"] [role="slider"] { background-color: #22c55e !important; }
    div[data-baseweb="input"] input {
        background: rgba(15, 23, 42, 0.95) !important;
        color: #e2e8f0 !important;
        border-color: rgba(125, 211, 252, 0.32) !important;
    }
    .stTabs [role="tab"] {
        background: rgba(15, 23, 42, 0.7) !important;
        border-color: var(--card-border) !important;
        color: #cbd5e1 !important;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(30, 41, 59, 0.92) !important;
        border-color: rgba(125, 211, 252, 0.4) !important;
        color: #f8fafc !important;
    }
</style>
""",
        unsafe_allow_html=True,
    )

ensure_model_and_data()

if "has_prediction" not in st.session_state:
    st.session_state.has_prediction = False
if "show_result" not in st.session_state:
    st.session_state.show_result = False
if "base_input" not in st.session_state:
    st.session_state.base_input = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

toggle_col_left, toggle_col_right = st.columns([7, 2])
with toggle_col_right:
    toggle_label = "🌙 " if st.session_state.theme_mode == "light" else "☀️ "
    if st.button(toggle_label, key="theme_toggle"):
        st.session_state.theme_mode = "dark" if st.session_state.theme_mode == "light" else "light"
        st.rerun()

st.markdown(
    """
<div class="hero">
    <div class="hero-title">🌱 Smart Agriculture Dashboard</div>
    <div class="hero-subtitle">Tab-based smart crop intelligence</div>
</div>
""",
    unsafe_allow_html=True,
)

tabs = st.tabs(["🌾 Prediction", "📊 Analysis", "🧪 Soil Health", "💬 AI Assistant"])

with tabs[0]:
    if not st.session_state.show_result:
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>🧾 Enter Soil & Climate Inputs</div>", unsafe_allow_html=True)
            st.markdown("<div class='input-help'>👉 Adjust the values below to analyze your farm conditions</div>", unsafe_allow_html=True)
            with st.form("crop_form"):
                left_col, right_col = st.columns(2)
                with left_col:
                    st.markdown("<div class='input-card'>", unsafe_allow_html=True)
                    st.markdown("<div class='input-title'>📦 Soil Nutrients</div>", unsafe_allow_html=True)
                    st.markdown("<div class='slider-wrap'>", unsafe_allow_html=True)
                    n = st.slider("🌿 Nitrogen (N):  ", min_value=0, max_value=300, value=90, step=1)
                    st.markdown("</div>", unsafe_allow_html=True)
                    st.markdown("<div class='slider-wrap'>", unsafe_allow_html=True)
                    p = st.slider("🧪 Phosphorus (P):  ", min_value=0, max_value=300, value=45, step=1)
                    st.markdown("</div>", unsafe_allow_html=True)
                    st.markdown("<div class='slider-wrap'>", unsafe_allow_html=True)
                    k = st.slider("⚡ Potassium (K):  ", min_value=0, max_value=300, value=45, step=1)
                    st.markdown("</div></div>", unsafe_allow_html=True)

                with right_col:
                    st.markdown("<div class='input-card'>", unsafe_allow_html=True)
                    st.markdown("<div class='input-title'>🌦️ Climate Conditions</div>", unsafe_allow_html=True)
                    st.markdown("<div class='slider-wrap'>", unsafe_allow_html=True)
                    temperature = st.slider("🌡️ Temperature:  ", min_value=0.0, max_value=60.0, value=26.0, step=0.1)
                    st.markdown("</div>", unsafe_allow_html=True)
                    st.markdown("<div class='slider-wrap'>", unsafe_allow_html=True)
                    humidity = st.slider("💧 Humidity:  ", min_value=0.0, max_value=100.0, value=70.0, step=0.1)
                    st.markdown("</div>", unsafe_allow_html=True)
                    st.markdown("<div class='slider-wrap'>", unsafe_allow_html=True)
                    rainfall = st.slider("🌧️ Rainfall:  ", min_value=0.0, max_value=400.0, value=120.0, step=1.0)
                    st.markdown("</div></div>", unsafe_allow_html=True)

                st.markdown("<div class='input-card'>", unsafe_allow_html=True)
                st.markdown("<div class='input-title'>⚗️ Soil Properties</div>", unsafe_allow_html=True)
                ph = st.slider("⚗️ pH Level:  ", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
                st.markdown("</div>", unsafe_allow_html=True)

                button_col_left, button_col_center, button_col_right = st.columns([1, 2, 1])
                with button_col_center:
                    st.markdown("<div class='analyze-btn-wrap'>", unsafe_allow_html=True)
                    submitted = st.form_submit_button("🚀 Analyze Farm")
                    st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        if submitted:
            st.session_state.base_input = {
                "N": float(n),
                "P": float(p),
                "K": float(k),
                "temperature": float(temperature),
                "humidity": float(humidity),
                "pH": float(ph),
                "rainfall": float(rainfall),
            }
            st.session_state.has_prediction = True
            st.session_state.show_result = True
            st.rerun()

if st.session_state.has_prediction and st.session_state.base_input:
    with st.spinner("Analyzing soil and climate data..."):
        current_input = dict(st.session_state.base_input)
        predictions = get_top_3_predictions(current_input)
        best_crop = predictions[0]["crop"]
        profitable_crop, expected_profit = get_most_profitable_crop(predictions)
        tips = soil_health_suggestions(current_input["N"], current_input["pH"])
        explanation = get_ai_explanation(best_crop, current_input)
        soil_quality, soil_color, soil_reasons = get_soil_health_report(current_input)
        risk_level, risk_color = get_risk_level(current_input)

    with tabs[0]:
        if st.session_state.show_result:
            with st.container():
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                back_left, back_mid, back_right = st.columns([1, 1.2, 1])
                with back_left:
                    if st.button("⬅ Back", key="back_to_form"):
                        st.session_state.show_result = False
                        st.rerun()
                st.markdown("<div class='section-title' style='text-align:center;'>🎯 Your Recommended Crop</div>", unsafe_allow_html=True)
                st.markdown(
                    f"<div style='text-align:center; font-size:2rem; font-weight:900; color:#1B5E20; margin:0.4rem 0 0.7rem 0;'>🌾 {best_crop.title()}</div>",
                    unsafe_allow_html=True,
                )
                primary_score = get_suitability_score(best_crop, current_input)
                best_profit = estimate_profit(best_crop)
                st.success("Main recommendation generated from current soil and climate inputs.")
                st.markdown(
                    f"<div style='text-align:center;'>📊 <strong>Confidence:</strong> {predictions[0]['confidence_pct']:.2f}%</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div style='text-align:center;'>💰 <strong>Profit:</strong> ₹{best_profit:,.0f} / acre</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div style='text-align:center;'>🎯 <strong>Suitability Score:</strong> {primary_score}/100</div>",
                    unsafe_allow_html=True,
                )
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>🤖 Why this crop?</div>", unsafe_allow_html=True)
                why_points = []
                if current_input["rainfall"] > 100:
                    why_points.append(f"High rainfall supports {best_crop.title()} growth.")
                if 6.0 <= current_input["pH"] <= 7.0:
                    why_points.append("Ideal soil pH improves nutrient absorption.")
                if current_input["N"] > 80:
                    why_points.append("High nitrogen level can improve crop yield.")
                if not why_points:
                    why_points.append("Overall soil and climate conditions match this crop profile.")
                for point in why_points:
                    st.markdown(f"- {point}")
                st.markdown("</div>", unsafe_allow_html=True)

    with tabs[1]:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>🤖 AI Explanation</div>", unsafe_allow_html=True)
            st.write(explanation)
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>📊 Suitability Score</div>", unsafe_allow_html=True)
            for pred in predictions:
                score = get_suitability_score(pred["crop"], current_input)
                st.write(f"- {pred['crop'].title()}: **{score}/100**")
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>💰 Profit Comparison</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='emphasis'>💰 Most Profitable Crop: {profitable_crop.title()}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='emphasis'>Estimated Profit: ₹{expected_profit:,.0f}</div>",
                unsafe_allow_html=True,
            )
            for pred in predictions:
                crop_profit = estimate_profit(pred["crop"])
                st.markdown(f"- **{pred['crop'].title()}**: ₹{crop_profit:,.0f} / acre")
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>⚠️ Risk Level</div>", unsafe_allow_html=True)
            st.markdown(
                f"<span class='risk-pill' style='background:{risk_color};'>⚠️ Risk Level: {risk_level}</span>",
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>🔮 What-If Scenario Analysis</div>", unsafe_allow_html=True)
            delta_rain = st.slider("Change Rainfall", min_value=-100, max_value=100, value=0, step=5)
            delta_temp = st.slider("Change Temperature", min_value=-10.0, max_value=10.0, value=0.0, step=0.5)

            simulated_input = dict(current_input)
            simulated_input["rainfall"] = max(0.0, current_input["rainfall"] + float(delta_rain))
            simulated_input["temperature"] = max(0.0, current_input["temperature"] + float(delta_temp))
            simulated_predictions = get_top_3_predictions(simulated_input)
            st.write(
                f"Adjusted prediction with Rainfall: **{simulated_input['rainfall']:.1f} mm**, "
                f"Temperature: **{simulated_input['temperature']:.1f} C**"
            )
            st.write(
                f"New best crop: **{simulated_predictions[0]['crop'].title()}** "
                f"({simulated_predictions[0]['confidence_pct']:.2f}% confidence)"
            )
            st.markdown("</div>", unsafe_allow_html=True)

    with tabs[2]:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>🧪 Soil Quality</div>", unsafe_allow_html=True)
            st.markdown(
                f"<span class='risk-pill' style='background:{soil_color};'>Soil Quality: {soil_quality}</span>",
                unsafe_allow_html=True,
            )
            for reason in soil_reasons:
                st.markdown(f"- {reason}")
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>🧪 Soil Suggestions</div>", unsafe_allow_html=True)
            for tip in tips:
                st.markdown(f"- {tip}")
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>📊 Top 3 Crop Confidence Chart</div>", unsafe_allow_html=True)
            labels = [item["crop"].title() for item in predictions]
            values = [item["confidence_pct"] for item in predictions]
            fig, ax = plt.subplots(figsize=(6.2, 3.6))
            bars = ax.bar(labels, values, color=["#2E7D32", "#66BB6A", "#A5D6A7"], width=0.58)
            ax.set_ylabel("Confidence (%)")
            ax.set_ylim(0, 100)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%", ha="center", fontsize=9)
            st.pyplot(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

else:
    with tabs[1]:
        st.info("Run prediction in the first tab to view analysis.")
    with tabs[2]:
        st.info("Run prediction in the first tab to view soil health.")
    with tabs[0]:
        if st.session_state.show_result:
            st.session_state.show_result = False

with tabs[3]:
    st.markdown("<br>", unsafe_allow_html=True)
    with st.container():
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>💬 AI Assistant</div>", unsafe_allow_html=True)
        user_question = st.text_input("Ask a question", placeholder="e.g., Best crop for dry soil?")
        if st.button("Ask AI"):
            answer = ai_chat_response(user_question)
            st.session_state.chat_history.append({"q": user_question, "a": answer})

        if st.session_state.chat_history:
            for item in reversed(st.session_state.chat_history[-4:]):
                st.markdown(f"**You:** {item['q']}")
                st.markdown(f"**AI:** {item['a']}")
                st.markdown("---")
        st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='footer'>Built with AI for Smart Farming 🌱</div>", unsafe_allow_html=True)
