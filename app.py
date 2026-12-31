
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Application configuration
st.set_page_config(
    page_title="Game Prediction",
    page_icon="🎮",
    layout="centered"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Application title
st.title("🎮 Game Category Prediction")

st.write(
    "Predict a game category using Height and Weight "
    "with the K-Nearest Neighbors algorithm."
)

st.divider()

# User input
st.subheader("Enter Your Details")

with st.form("prediction_form"):

    height = st.number_input(
        "Height (cm)",
        min_value=100,
        max_value=220,
        value=170
    )

    weight = st.number_input(
        "Weight (kg)",
        min_value=20,
        max_value=150,
        value=65
    )

    submitted = st.form_submit_button("Predict Game")

# Prediction
if submitted:

    input_data = pd.DataFrame({
        'Height': [height],
        'Weight': [weight]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Game Category: {prediction[0]}"
    )

    # Prediction probabilities
    probabilities = model.predict_proba(input_data)[0]

    probability_df = pd.DataFrame({
        'Game': model.classes_,
        'Neighbour Vote Share': probabilities
    })

    st.subheader("Prediction Breakdown")

    st.bar_chart(
        probability_df.set_index("Game")
    )

    st.dataframe(
        probability_df.style.format({
            "Neighbour Vote Share": "{:.2%}"
        }),
        use_container_width=True
    )

st.divider()

st.caption(
    "Machine Learning Project | KNN Classification"
)

st.caption(
    "Training data range: Height 130–188 cm, "
    "Weight 35–88 kg. Predictions outside these ranges "
    "may be less reliable."
)
