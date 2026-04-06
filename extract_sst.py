import numpy as np
import xarray as xr

# -----------------------------
# Create dummy SST dataset
# -----------------------------
def load_dataset():
    time = 100
    lat = 20
    lon = 20

    # realistic SST range (25–30°C)
    data = 25 + 5 * np.random.rand(time, lat, lon)

    ds = xr.DataArray(
        data,
        dims=["time", "latitude", "longitude"],
        coords={
            "time": np.arange(time),
            "latitude": np.linspace(-90, 90, lat),
            "longitude": np.linspace(0, 360, lon),
        }
    ).to_dataset(name="thetao")

    return ds


# Load dataset once
ds = load_dataset()


# -----------------------------
# Get SST
# -----------------------------
def get_sst(lat, lon):
    return ds["thetao"].sel(
        latitude=lat,
        longitude=lon,
        method="nearest"
    )


# -----------------------------
# Predict SST
# -----------------------------
def predict_sst(lat, lon):
    data = get_sst(lat, lon).values

    # remove NaNs (safe)
    data = data[~np.isnan(data)]

    if len(data) < 10:
        raise ValueError("Not enough data")

    return float(np.mean(data[-10:]))