import streamlit as st
from PIL import Image
from gradcam import LungGradCAM

st.set_page_config(
    page_title="Explainable AI - Lung Cancer Grad-CAM",
    layout="centered",
)

st.title("Explainable AI for Lung Cancer Detection")
st.caption("CNN Prediction + Grad-CAM Visual Explanation")

CLASS_NAMES = ["Normal / Non-Cancer", "Lung Cancer / Suspicious"]
WEIGHTS_PATH = None  # We will connect trained weights here after training


@st.cache_resource
def load_explainer(weights_path):
    return LungGradCAM(num_classes=len(CLASS_NAMES), weights_path=weights_path)


explainer = load_explainer(WEIGHTS_PATH)

uploaded_file = st.file_uploader(
    "Upload a Lung CT Image",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    with st.spinner("Running CNN and generating Grad-CAM..."):
        result = explainer.predict_and_explain(image)

    pred_label = CLASS_NAMES[result["pred_idx"]]
    confidence_pct = result["pred_prob"] * 100

    st.subheader("Prediction Result")
    st.write(f"**Predicted Class:** {pred_label}")
    st.write(f"**Prediction Probability:** {confidence_pct:.2f}%")

    st.subheader("Grad-CAM Visualization")
    st.image(result["original"], caption="Resized CT Image", use_container_width=True)
    st.image(result["heatmap"], caption="Grad-CAM Heatmap", use_container_width=True)
    st.image(result["overlay"], caption="Grad-CAM Overlay on CT", use_container_width=True)

    st.info(
        "Educational/research prototype only. Not intended for clinical diagnosis."
    )
  
