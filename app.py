"""MediScan: Streamlit demo for skin-lesion classification with Grad-CAM.

Run:  streamlit run app.py
Research / educational demo only. Not a medical device.
"""
import json
import os

import matplotlib.pyplot as plt
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from utils.classes import CLASS_CODES, CLASS_NAMES
from utils.gradcam import apply_gradcam
from utils.weights import get_device, load_trained_model

st.set_page_config(page_title="MediScan", layout="centered")


@st.cache_resource
def get_model():
    return load_trained_model(get_device())


def predict_probs(model, image):
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    device = next(model.parameters()).device
    x = transform(image).unsqueeze(0).to(device, dtype=torch.float32)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def plot_probs(probs):
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.barh(CLASS_NAMES, probs, color="skyblue")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Probability")
    for bar in bars:
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f}", va="center")
    fig.tight_layout()
    return fig


st.title("MediScan: Skin Lesion Classifier")
st.warning("Research and educational demo only. It is not a medical device and must not be used for diagnosis. "
           "See a dermatologist about any skin concern.")
st.markdown(
    "Upload a **dermoscopic** image of a skin lesion. A ResNet-50 trained on HAM10000 predicts one of 7 lesion "
    "types, and Grad-CAM highlights the region that drove the prediction."
)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    with st.spinner("Loading model and analysing..."):
        model = get_model()
        probs = predict_probs(model, image)
        pred_idx = int(probs.argmax())
        uploaded_file.seek(0)
        heatmap_img, _ = apply_gradcam(model, uploaded_file, class_idx=pred_idx)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Uploaded image**")
        st.image(image, use_container_width=True)
    with col2:
        st.markdown("**Grad-CAM**")
        st.image(heatmap_img, use_container_width=True)

    st.markdown(f"### Prediction: {CLASS_NAMES[pred_idx]}")
    st.markdown(f"Probability: **{probs[pred_idx]:.1%}**")
    st.pyplot(plot_probs(probs))

    info_path = os.path.join("disease_info", f"{CLASS_CODES[pred_idx]}.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        st.markdown("### About this condition")
        st.markdown(
            f"- **Description:** {info.get('description', '-')}\n"
            f"- **Causes:** {', '.join(info.get('causes', []))}\n"
            f"- **Symptoms:** {', '.join(info.get('symptoms', []))}\n"
            f"- **Treatment:** {', '.join(info.get('treatment', []))}"
        )

st.markdown("---")
st.markdown("Built by [Abir Das](https://www.linkedin.com/in/abirdas-ai) · "
            "[Code](https://github.com/AbirDas-5151/MediScan-AI) · "
            "[Model](https://huggingface.co/Abir9/mediscan-resnet50-ham10000)")
