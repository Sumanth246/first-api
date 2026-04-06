from fastapi import FastAPI, HTTPException
from extract_sst import predict_sst
import numpy as np

app = FastAPI()


# -----------------------------
# Root endpoint
# -----------------------------
@app.get("/")
def home():
    return {"message": "SST Forecast API is running 🚀"}


# -----------------------------
# Prediction endpoint
# -----------------------------
@app.get("/predict")
def predict(lat: float, lon: float):
    try:
        # Validate coordinates
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise HTTPException(status_code=400, detail="Invalid coordinates")

        # Handle longitude (0–360 datasets)
        if lon < 0:
            lon = lon + 360

        # Call prediction function
        prediction = predict_sst(lat, lon)

        return {
            "latitude": float(lat),
            "longitude": float(lon),
            "predicted_sst": float(prediction)
        }

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))