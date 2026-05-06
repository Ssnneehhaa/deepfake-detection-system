import streamlit as st
import torch
import os
import tempfile
import sys
import gdown

# 🔥 Fix import path
sys.path.append(os.path.abspath("."))

from model.model import DeepfakeDetector
from utils.predict import predict_video

# =========================
# DOWNLOAD MODEL IF MISSING
# =========================
if not os.path.exists("model.pt"):
    url = "https://drive.google.com/uc?id=1NalmAln-9p509aqsA8JPszn9bykRTV1S"
    gdown.download(url, "model.pt", quiet=False)

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model = DeepfakeDetector(num_classes=2)
    model.load_state_dict(torch.load("model.pt", map_location='cpu'))
    model.eval()
    return model

model = load_model()

# =========================
# UI
# =========================
st.title("🎭 Deepfake Detection System")

uploaded_file = st.file_uploader("Upload a video", type=["mp4"])

if uploaded_file is not None:
    st.video(uploaded_file)

    # 🔥 SAVE FILE PROPERLY
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, "input.mp4")

    with open(video_path, "wb") as f:
        f.write(uploaded_file.read())

    st.write("Processing... ⏳")

    # 🔥 PASS CORRECT PATH
    prediction, confidence = predict_video(model, None, None, video_path)

    # Handle result
    if prediction == 0:
        result = "FAKE"
    elif prediction == 1:
        result = "REAL"
    else:
        result = "UNCERTAIN"

    st.subheader(f"Prediction: {result}")
    st.write(f"Confidence: {confidence:.2f}%")

   