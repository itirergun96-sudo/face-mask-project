import streamlit as st
import numpy as np
import cv2
from tensorflow import keras

# Model yükle
model = keras.models.load_model("face_mask_model.h5")

class_names = ["With Mask", "Without Mask"]

st.title("Face Mask Detection")

uploaded_file = st.file_uploader("Bir yüz görüntüsü yükle", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    st.image(img, caption="Yüklenen görüntü", use_column_width=True)

    resized = cv2.resize(img, (224, 224)) / 255.0
    prediction = model.predict(np.expand_dims(resized, axis=0))
    label = class_names[np.argmax(prediction)]

    st.subheader(f"Tahmin: {label}")
