import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# --- LOAD ASSETS ---
# Load the ANN model and the MinMaxScaler
model = load_model('model_ann.h5')
with open('scaler (1).pkl', 'rb') as f:
    scaler = pickle.load(f)

# --- APP INTERFACE ---
st.title("🏡 House Price Prediction App")
st.write("Enter the house details below to estimate the market price.")

# Create two columns for a better layout
col1, col2 = st.columns(2)

with col1:
    bedrooms = st.number_input("Bedrooms", min_value=0, value=3)
    sqft_living = st.number_input("Living Area (sqft)", min_value=300, value=1500)
    floors = st.number_input("Floors", min_value=1.0, step=0.5, value=1.0)
    view = st.slider("View Rating (0-4)", 0, 4, 0)
    sqft_above = st.number_input("Sqft Above Ground", min_value=300, value=1200)
    yr_built = st.number_input("Year Built", min_value=1900, max_value=2026, value=1990)

with col2:
    bathrooms = st.number_input("Bathrooms", min_value=0.0, step=0.25, value=2.0)
    sqft_lot = st.number_input("Lot Size (sqft)", min_value=300, value=5000)
    waterfront = st.selectbox("Waterfront", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    condition = st.slider("Condition (1-5)", 1, 5, 3)
    sqft_basement = st.number_input("Sqft Basement", min_value=0, value=0)
    yr_renovated = st.number_input("Year Renovated (0 if never)", min_value=0, max_value=2026, value=0)

# --- PREDICTION LOGIC ---
if st.button("Predict Price"):
    # Organize input into the exact order the scaler expects
    input_data = np.array([[
        bedrooms, bathrooms, sqft_living, sqft_lot, floors, 
        waterfront, view, condition, sqft_above, 
        sqft_basement, yr_built, yr_renovated
    ]])
    
    # Scale inputs
    input_scaled = scaler.transform(input_data)
    
    # Predict
    prediction = model.predict(input_scaled)
    
    # Show result
    st.success(f"### Estimated Price: ${prediction[0][0]:,.2f}")