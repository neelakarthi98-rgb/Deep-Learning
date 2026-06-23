import os
import sys
import streamlit as st
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))
from predict import predict_image

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="centered")

st.title("🌿 Plant Disease Detection using CNN")


uploaded_file = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    try:
        label, confidence = predict_image(uploaded_file)
        st.success(f"Prediction: {label}")
        st.info(f"Confidence: {confidence:.2f}%")

        if "healthy" in label.lower():
            st.write("✅ Leaf healthy.")
        else:
            st.write("⚠️ Leaf disease symptoms . Confirm Agriculture expert.")
    except Exception as e:
        st.error(str(e))
        st.write("First dataset add and train: `python src/train.py`")

st.markdown("---")
st.subheader("Dataset Folder Format")
st.code("""
dataset/
  train/
    Healthy/
    Diseased/
  val/
    Healthy/
    Diseased/
""")
