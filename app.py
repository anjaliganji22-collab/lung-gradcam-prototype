import streamlit as st
from PIL import Image
from gradcam import LungGradCAM

st.set_page_config(
    page_title="Lung Cancer Detection with Grad-CAM",
    page_icon="🫁",
    layout="wide",
)

# Clean dark theme styling matching your layout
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
    .footer-text {
        font-size: 0.85rem;
        color: #9CA3AF;
        line-height: 1.7;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CLASS_NAMES = ["Benign", "Malignant", "Normal"]
WEIGHTS_PATH = None  # Update to "model/lung_cnn.pth" once trained


@st.cache_resource
def load_explainer(weights_path):
    return LungGradCAM(num_classes=len(CLASS_NAMES), weights_path=weights_path)


explainer = load_explainer(WEIGHTS_PATH)

# Header Section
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

# Two-Column Main Workspace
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

        pred_label = CLASS_NAMES[result["pred_idx"]]
        confidence_pct = result["pred_prob"] * 100
        probs = result["probs"]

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

        # Class probabilities
        for idx, name in enumerate(CLASS_NAMES):
            p = float(probs[idx])
            st.write(f"**{name}:** {p * 100:.2f}%")
            st.progress(min(max(p, 0.0), 1.0))

        # Grad-CAM Heatmap & Overlay
        st.markdown("#### Grad-CAM Visual Explanation")
        g1, g2 = st.columns(2)
        with g1:
            st.image(result["heatmap"], caption="Grad-CAM Heatmap", use_container_width=True)
        with g2:
            st.image(result["overlay"], caption="Overlay on CT", use_container_width=True)

# Clean Divider & Footer
st.markdown("---")
st.markdown(
    """
    <div class="footer-text">
        <b>Built by Anjali | Model: ResNet-18 + Grad-CAM | Project: Lung Cancer Detection</b><br>
        ⚠️ <i>Disclaimer: This is an academic project demo, not for real medical diagnosis.</i>
    </div>
    """,
    unsafe_allow_html=True,
        )
