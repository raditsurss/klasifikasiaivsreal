import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Judul aplikasi
st.title("Klasifikasi Gambar AI vs Asli")
st.write("Upload gambar untuk mengetahui apakah gambar tersebut hasil AI atau gambar asli.")

# Load model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model_ai_vs_real.h5")
    return model

model = load_model()

# Upload gambar
uploaded_file = st.file_uploader(
    "Upload gambar",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar yang diunggah", use_column_width=True)

    # Preprocessing
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediksi
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)

    labels = ["REAL", "AI"]

    st.subheader("Hasil Prediksi:")
    st.success(f"Gambar ini diprediksi sebagai: **{labels[class_idx]}**")
