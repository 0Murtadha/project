import streamlit as st
import pandas as pd
import joblib
import requests
import os

# Page configuration
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗")

MODEL_URL = "https://huggingface.co/Murtahda/car_prediction/resolve/main/car_price_model.pkl"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "car_price_model.pkl")

# Load the saved model and extract categories directly from the pipeline
@st.cache_resource
def load_assets():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model..."):
            response = requests.get(MODEL_URL)
            response.raise_for_status()
            with open(MODEL_PATH, "wb") as f:
                f.write(response.content)
                
    model = joblib.load(MODEL_PATH)
    
    # Extract exact categories learned by the OneHotEncoder during training
    ohe = model.named_steps['preprocessor'].named_transformers_['cat']
    genmodels = list(ohe.categories_[0])
    colors = list(ohe.categories_[1])
    bodytypes = list(ohe.categories_[2])
    
    return model, genmodels, colors, bodytypes

model, genmodel_list, COLOR_OPTIONS, BODYTYPE_OPTIONS = load_assets()

# Most frequent Ford model in the UK DVM-CAR dataset
DEFAULT_FALLBACK_GENMODEL = "Fiesta"

# UI Layout
st.title("🚗 Car Price Predictor")
st.write("Enter the vehicle details below to estimate its market price.")

# Single Combined Search + Dropdown Bar (allows typing custom/unlisted names)
genmodel = st.selectbox(
    "Genmodel",
    options=genmodel_list,
    index=None,
    accept_new_options=True,
    placeholder="Type or select a Genmodel (press Enter if unlisted)..."
)

# Color and Bodytype Inputs (populated directly from your trained model)
col1, col2 = st.columns(2)
with col1:
    color = st.selectbox("Color", options=COLOR_OPTIONS)
with col2:
    bodytype = st.selectbox("Bodytype", options=BODYTYPE_OPTIONS)

# Numeric Inputs
runned_miles = st.number_input("Runned Miles", min_value=0, max_value=500000, value=30000, step=1000)
engine_size = st.number_input("Engine Size (L)", min_value=0.6, max_value=8.0, value=1.6, step=0.1)
reg_year = st.number_input("First Registration Year", min_value=2000, max_value=2100, value=2018, step=1)

# Prediction Trigger
if st.button("Predict Price", type="primary"):
    # Map existing genmodel (case-insensitive) or silently fall back to Fiesta
    valid_lookup = {str(g).strip().lower(): g for g in genmodel_list}
    
    if genmodel and str(genmodel).strip().lower() in valid_lookup:
        model_genmodel = valid_lookup[str(genmodel).strip().lower()]
    else:
        model_genmodel = DEFAULT_FALLBACK_GENMODEL

    # Create a DataFrame with the exact column names used during training
    input_data = pd.DataFrame([{
        'Runned_Miles': runned_miles,
        'Genmodel': model_genmodel,
        'Engin_size': engine_size,
        'Reg_year': reg_year,
        'Color': color,
        'Bodytype': bodytype
    }])
    
    # Generate prediction
    prediction = model.predict(input_data)[0]
    
    # Display result
    st.success(f"### Estimated Price: ${prediction:,.2f}")
