import streamlit as st
import pickle
import pandas as pd
import numpy as np
import os

# Page config
st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction System")
st.write("Enter house details to predict the selling price.")

# Load model safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model", "house_price_model.pkl")

with open(model_path, "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
scaler = model_data["scaler"]
columns = model_data["columns"]

# User inputs
overall_qual = st.slider("Overall Quality", 1, 10, 5)
gr_liv_area = st.number_input("Living Area (sq ft)", min_value=200, step=50)
total_bsmt = st.number_input("Total Basement Area", min_value=0, step=50)
garage_cars = st.selectbox("Garage Capacity (cars)", [0, 1, 2, 3, 4])
year_built = st.number_input("Year Built", min_value=1800, max_value=2025, step=1)
neighborhood = st.text_input("Neighborhood (e.g. NAmes, CollgCr)")

if st.button("Predict House Price"):
    input_data = {
        "OverallQual": overall_qual,
        "GrLivArea": gr_liv_area,
        "TotalBsmtSF": total_bsmt,
        "GarageCars": garage_cars,
        "YearBuilt": year_built,
        "Neighborhood": neighborhood
    }

    df = pd.DataFrame([input_data])
    df = pd.get_dummies(df)
    df = df.reindex(columns=columns, fill_value=0)

    scaled_data = scaler.transform(df)
    prediction = model.predict(scaled_data)[0]

    st.success(f"💰 Estimated House Price: ${prediction:,.2f}")
