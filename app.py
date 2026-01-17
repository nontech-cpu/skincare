import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
from PIL import Image

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="Skin Disease Detection & Recommendation",
    layout="wide"
)

st.title("🧴 Skin Disease Detection & Skincare Recommendation")
st.write("Upload a skin image to detect skin condition and get product recommendations.")

# -----------------------------
# Load CNN Model
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/final_skin_disease_model.h5")

model = load_model()

# -----------------------------
# Load Recommendation Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/recommendation_skincare.csv")
    df["Skin type"] = df["Skin type"].str.lower()
    df["Concern"] = df["Concern"].str.lower()
    return df

df = load_data()

# -----------------------------
# Disease → Concern Mapping
# -----------------------------
disease_to_concern = {
    "acne": ["acne", "pimples", "whitehead", "blackhead"],
    "eczema": ["hydration", "sensitive", "barrier"],
    "pigmentation": [
        "pigmentation",
        "dark spots",
        "hyperpigmentation",
        "melasma",
        "tan",
        "tanning"
    ],
    "infection": ["acne"]
}

# -----------------------------
# Detect Product Type
# -----------------------------
def detect_product_type(product_name):
    name = product_name.lower()
    if "serum" in name:
        return "serum"
    elif "moisturizer" in name or "gel" in name or "lotion" in name:
        return "moisturizer"
    elif "cream" in name:
        return "cream"
    else:
        return "other"

df["product_type"] = df["Product"].apply(detect_product_type)

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_by_category(predicted_disease, user_skin_type, df, top_n=3):
    if predicted_disease in ["benign", "malign"]:
        return {}

    concerns = disease_to_concern.get(predicted_disease, [])

    filtered = df[df["Concern"].apply(
        lambda x: any(c in x for c in concerns)
    )]

    filtered = filtered[filtered["Skin type"].str.contains(user_skin_type)]

    return {
        "Serums": filtered[filtered["product_type"] == "serum"].head(top_n),
        "Moisturizers": filtered[filtered["product_type"] == "moisturizer"].head(top_n),
        "Creams": filtered[filtered["product_type"] == "cream"].head(top_n),
    }

# -----------------------------
# Image Upload & Preprocessing
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload a skin image",
    type=["jpg", "jpeg", "png"]
)

def preprocess_image(image):
    image = image.resize((224, 224))
    image = image.convert("RGB")
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -----------------------------
# Prediction + Recommendation
# -----------------------------
CLASS_NAMES = [
    "acne",
    "eczema",
    "pigmentation",
    "benign",
    "malign",
    "infection"
]

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=300)

    processed_image = preprocess_image(image)

    preds = model.predict(processed_image)
    pred_index = np.argmax(preds)
    pred_confidence = np.max(preds)
    predicted_disease = CLASS_NAMES[pred_index]

    st.subheader("🧠 Prediction Result")
    st.write(f"**Predicted condition:** {predicted_disease.capitalize()}")
    st.write(f"**Confidence:** {pred_confidence * 100:.2f}%")

    st.subheader("🧑‍⚕️ Select Your Skin Type")
    user_skin_type = st.selectbox(
        "Choose your skin type",
        ["oily", "dry", "normal", "combination", "sensitive"]
    )

    st.subheader("🧴 Recommended Products")

    if predicted_disease in ["benign", "malign"]:
        st.warning("⚠️ Please consult a dermatologist. Product recommendation is not advised.")
    else:
        results = recommend_by_category(predicted_disease, user_skin_type, df)

        for category, products in results.items():
            st.markdown(f"### {category}")

            if products.empty:
                st.write("No products found for this category.")
            else:
                for _, row in products.iterrows():
                    st.image(row["product_pic"], width=120)
                    st.markdown(f"**{row['Product']}**")
                    st.markdown(f"[Buy Here]({row['product_url']})")
                    st.markdown("---")
