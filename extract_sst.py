import xarray as xr
import numpy as np
import os

# -----------------------------
# Load dataset (safe path)
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "small_sst.nc")

if not os.path.exists(file_path):
    raise FileNotFoundError(f"Dataset not found at {file_path}")

ds = xr.open_dataset(file_path)


# -----------------------------
# Helper: Detect coordinate names
# -----------------------------
def get_coord_names(data):
    lat_name = "latitude" if "latitude" in data.coords else "lat"
    lon_name = "longitude" if "longitude" in data.coords else "lon"
    return lat_name, lon_name


# -----------------------------
# Extract SST (surface)
# -----------------------------
def get_sst(lat, lon):
    lat_name, lon_name = get_coord_names(ds)

    sst = ds["thetao"].sel(
        {lat_name: lat, lon_name: lon},
        method="nearest"
    )

    # Handle depth dimension
    if "depth" in sst.dims:
        sst = sst.isel(depth=0)
    elif "deptht" in sst.dims:
        sst = sst.isel(deptht=0)

    return sst


# -----------------------------
# Forecast function
# -----------------------------
def predict_sst(lat, lon):
    data = get_sst(lat, lon).values

    # Remove NaNs
    data = data[~np.isnan(data)]

    if len(data) == 0:
        raise ValueError("No ocean data at this location")

    if len(data) < 10:
        raise ValueError("Not enough data")

    recent = data[-10:]
    prediction = float(np.mean(recent))

    return prediction
# -----------------------------
# Test (run this file directly)
# -----------------------------
if __name__ == "__main__":
    pred = predict_sst(10, 80)
    print("Predicted SST:", pred)