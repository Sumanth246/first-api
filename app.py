import streamlit as st
import requests

st.set_page_config(page_title="SST Forecast", layout="centered")

st.title("🌊 Sea Surface Temperature Forecast")

st.markdown("Enter location to predict SST")

# Input fields
lat = st.slider("Latitude", -10.0, 30.0, 10.0)
lon = st.slider("Longitude", 60.0, 100.0, 80.0)

# Button
if st.button("Predict SST"):
    url = f"http://127.0.0.1:8000/predict?lat={lat}&lon={lon}"
    
    response = requests.get(url)
    data = response.json()
    
    st.success(f"🌡️ Predicted SST: {data['predicted_sst']} °C")