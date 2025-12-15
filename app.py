import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

st.set_page_config(page_title="Skin Cancer Detection", layout="centered")

@st.cache_resource
def load_trained_model():
    return load_model("skin_cancer_cnn_FINAL_norm.h5", compile=False)

model = load_trained_model()

st.title("🩺 Skin Cancer Detection")
st.write("Upload a skin lesion image to predict **Benign** or **Malignant**")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img = img.resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        st.error(f"⚠️ Malignant (Confidence: {prediction:.2f})")
    else:
        st.success(f"✅ Benign (Confidence: {1 - prediction:.2f})")
