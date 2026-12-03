import streamlit as st
from PIL import Image
from gradcam import LungGradCAM

st.set_page_config(
    page_title="Lung Cancer Detection with Grad-CAM",
    page_icon="🫁",
    layout="wide",
)

st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1150px;
    }
    .main-title {
        font-size: 2.35rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 0.25rem;
        line-height: 1.2;
    }
    .sub-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #E5E7EB;
        margin-bottom: 0.5rem;
    }
    .desc-text {
        font-size: 0.95rem;
        color: #9CA3AF;
        margin-bottom: 1.5rem;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #FFFFFF;
        margin-bottom: 0.75rem;
    }
    .prediction-card {
        background-color: #161B22;
        border: 1px solid #262C36;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CLASS_NAMES = ["Benign", "Malignant", "Normal"]
WEIGHTS_PATH = None


@st.cache_resource
def load_explainer(num_classes, weights_path):
    return LungGradCAM(num_classes=num_classes, weights_path=weights_path)


explainer = load_explainer(len(CLASS_NAMES), WEIGHTS_PATH)

st.markdown(
    '<div class="main-title">🫁 Lung Cancer Detection with Grad-CAM</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Explainable AI for Lung CT Scan Classification</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="desc-text">Upload a lung CT scan image and our AI will predict Benign / Malignant / Normal and show where it is looking using Grad-CAM heatmaps.</div>',
    unsafe_allow_html=True,
)

col_upload, col_pred = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown('<div class="section-header">📤 Upload CT Scan</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a CT image...",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Lung CT Scan", use_container_width=True)

with col_pred:
    st.markdown('<div class="section-header">🔍 AI Prediction</div>', unsafe_allow_html=True)

    if uploaded_file is None:
        st.info("Upload a lung CT scan on the left to view the predicted class, confidence score, and Grad-CAM heatmap.")
    else:
        with st.spinner("Analyzing CT scan with ResNet-18 + Grad-CAM..."):
            result = explainer.predict_and_explain(image)

        probs = result["probs"]
        num_probs = len(probs)
        pred_idx = min(int(result["pred_idx"]), num_probs - 1)
        pred_label = (
            CLASS_NAMES[pred_idx]
            if pred_idx < len(CLASS_NAMES)
            else f"Class {pred_idx}"
        )
        confidence_pct = float(probs[pred_idx]) * 100

        st.markdown(
            f"""
            <div class="prediction-card">
                <div style="font-size:0.85rem; color:#9CA3AF;">Predicted Class</div>
                <div style="font-size:1.6rem; font-weight:700; color:#38BDF8; margin-bottom:0.4rem;">{pred_label}</div>
                <div style="font-size:0.95rem; color:#E5E7EB;">Confidence: <b>{confidence_pct:.2f}%</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for idx in range(num_probs):
            name = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"Class {idx}"
            p = float(probs[idx])
            st.write(f"**{name}:** {p * 100:.2f}%")
            st.progress(min(max(p, 0.0), 1.0))

        st.markdown("#### Grad-CAM Visual Explanation")
        g1, g2 = st.columns(2)
        with g1:
            st.image(result["heatmap"], caption="Grad-CAM Heatmap", use_container_width=True)
        with g2:
            st.image(result["overlay"], caption="Overlay on CT", use_container_width=True)
            
