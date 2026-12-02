import cv2
import numpy as np
import streamlit as st
from PIL import Image
from gradcam import LungGradCAM

st.set_page_config(
    page_title="PneumoScan XAI | Lung Cancer Grad-CAM",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS for sleek medical-grade UI & mobile responsiveness
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Hide default Streamlit branding for a cleaner look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #0C4A6E 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(0, 212, 255, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0.2rem 0 0.4rem 0;
        line-height: 1.25;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.5;
    }

    .metric-card {
        background: #101828;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.8rem;
    }
    .metric-label {
        color: #94A3B8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .status-normal {
        color: #34D399;
    }
    .status-alert {
        color: #FB7185;
    }

    .pipeline-box {
        background: rgba(16, 24, 40, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        color: #E2E8F0;
        font-size: 0.86rem;
        text-align: center;
        margin-bottom: 1.2rem;
    }
    .pipeline-arrow {
        color: #38BDF8;
        font-weight: 700;
        margin: 0 0.35rem;
    }

    .legend-bar {
        height: 10px;
        border-radius: 999px;
        background: linear-gradient(90deg, #00008B 0%, #00FFFF 35%, #FFFF00 70%, #FF0000 100%);
        margin: 0.4rem 0 0.25rem 0;
    }
    .legend-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.75rem;
        color: #94A3B8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Class configuration
CLASS_NAMES = ["Normal / Non-Cancer", "Lung Cancer / Suspicious"]
WEIGHTS_PATH = None  # Update to "model/lung_cnn.pth" once trained


@st.cache_resource
def load_explainer(weights_path):
    return LungGradCAM(num_classes=len(CLASS_NAMES), weights_path=weights_path)


explainer = load_explainer(WEIGHTS_PATH)

# Hero Header
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">EXPLAINABLE AI • GRAD-CAM DIAGNOSTIC VISUALIZER</div>
        <div class="hero-title">🫁 PneumoScan XAI</div>
        <p class="hero-sub">
            Visualizing Convolutional Neural Network attention on thoracic CT scans using
            Gradient-weighted Class Activation Mapping (Grad-CAM).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Methodology Flow Banner
st.markdown(
    """
    <div class="pipeline-box">
        <b>CT Scan</b> <span class="pipeline-arrow">→</span>
        <b>ResNet-18 CNN</b> <span class="pipeline-arrow">→</span>
        <b>Class Probability</b> <span class="pipeline-arrow">→</span>
        <b>Grad-CAM Gradients</b> <span class="pipeline-arrow">→</span>
        <b>Attention Overlay</b>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
with st.sidebar:
    st.header("Visualization Settings")
    overlay_alpha = st.slider(
        "Heatmap Overlay Intensity",
        min_value=0.1,
        max_value=0.9,
        value=0.45,
        step=0.05,
        help="Adjust transparency of the Grad-CAM attention map over the CT scan.",
    )
    st.markdown("---")
    st.markdown("**Model Backbone:** ResNet-18")
    st.markdown("**Target Layer:** `layer4[-1]`")
    st.markdown("**Input Resolution:** `224 × 224 RGB`")
    if WEIGHTS_PATH is None:
        st.warning("Running in demo mode with base pretrained weights. Connect trained CT weights for domain predictions.")

# Upload Section
uploaded_file = st.file_uploader(
    "Upload a Lung CT Slice (PNG, JPG, JPEG)",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is None:
    st.info("Upload a lung CT image above to inspect model predictions and Grad-CAM attention regions.")
else:
    image = Image.open(uploaded_file)

    with st.spinner("Analyzing CT scan and computing Grad-CAM gradients..."):
        result = explainer.predict_and_explain(image)

    pred_idx = result["pred_idx"]
    pred_label = CLASS_NAMES[pred_idx]
    confidence_pct = result["pred_prob"] * 100
    probs = result["probs"]

    # Dynamic custom blend based on slider
    custom_overlay = cv2.addWeighted(
        result["original"],
        1.0 - overlay_alpha,
        result["heatmap"],
        overlay_alpha,
        0,
    )

    status_class = "status-normal" if pred_idx == 0 else "status-alert"

    st.markdown("### Diagnostic Output")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Predicted Class</div>
                <div class="metric-value {status_class}">{pred_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Prediction Confidence</div>
                <div class="metric-value">{confidence_pct:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Class Probability Breakdown
    with st.expander("Class Probability Distribution", expanded=True):
        for idx, class_name in enumerate(CLASS_NAMES):
            prob_val = float(probs[idx])
            st.write(f"**{class_name}** — `{prob_val * 100:.2f}%`")
            st.progress(min(max(prob_val, 0.0), 1.0))

    # Interactive Grad-CAM Visualization
    st.markdown("### Grad-CAM Visual Explanation")

    tab_compare, tab_overlay, tab_heatmap, tab_original = st.tabs(
        ["Side-by-Side View", "Grad-CAM Overlay", "Raw Heatmap", "Original CT"]
    )

    with tab_compare:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(result["original"], caption="1. Input CT (224×224)", use_container_width=True)
        with c2:
            st.image(result["heatmap"], caption="2. Grad-CAM Heatmap", use_container_width=True)
        with c3:
            st.image(custom_overlay, caption="3. Attention Overlay", use_container_width=True)

    with tab_overlay:
        st.image(custom_overlay, caption="Grad-CAM Attention Overlay on CT Scan", use_container_width=True)

    with tab_heatmap:
        st.image(result["heatmap"], caption="Spatial Activation Heatmap (JET Colormap)", use_container_width=True)

    with tab_original:
        st.image(result["original"], caption="Preprocessed Input CT Image", use_container_width=True)

    # Colorbar Legend for Clinical Interpretability
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">Attention Activation Scale</div>
            <div class="legend-bar"></div>
            <div class="legend-labels">
                <span>Low Influence (Blue)</span>
                <span>Moderate (Cyan / Yellow)</span>
                <span>High Model Focus (Red)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Research Question & Interpretability Notes"):
        st.markdown(
            """
            * **Research Question:** *Do model attention regions correspond to clinically relevant pulmonary regions?*
            * **How Grad-CAM Works:** Gradients of the target class score flow backward into the final convolutional layer (`layer4[-1]`), weighting feature maps by importance to highlight the exact spatial regions driving the prediction.
            * **Disclaimer:** This tool is an academic research prototype and is not validated for clinical medical diagnosis.
            """
        )
        
