
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent

SAVED = joblib.load(HERE / "model.pkl")
MODEL = SAVED["model"]
FEATURE_NAMES = SAVED["feature_names"]

STATIONS = pd.read_csv(HERE / "bihar_stations.csv", dtype={"sensor_id": str})
STATIONS["x"] = (STATIONS["longitude"] - 85.5) * 100.3
STATIONS["y"] = (STATIONS["latitude"] - 25.7) * 110.6
SENSOR_IDS = STATIONS["sensor_id"].tolist()

coords = STATIONS[["x", "y"]].to_numpy()
nearest = NearestNeighbors(n_neighbors=11).fit(coords)
_, positions = nearest.kneighbors(coords)

NEIGHBOURS = {}
for i, sid in enumerate(SENSOR_IDS):
    NEIGHBOURS[sid] = [
        STATIONS.iloc[j]["sensor_id"]
        for j in positions[i]
        if STATIONS.iloc[j]["sensor_id"] != sid
    ][:10]


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    issue_time = pd.Timestamp(issue_time)
    times = pd.date_range(end=issue_time, periods=168, freq="h")
    h = history.reindex(index=times, columns=SENSOR_IDS).astype(float)

    # Fill occasional missing historical readings using time interpolation.
    h = h.interpolate(method="linear", limit_direction="both").ffill().bfill()

    current = h.iloc[-1]
    network_now = current.mean()
    network_mean_24 = h.iloc[-24:].to_numpy().mean()
    network_mean_168 = h.to_numpy().mean()
    network_std = current.std()
    network_trend_24h = (
        h.iloc[-24:].to_numpy().mean()
        - h.iloc[-48:-24].to_numpy().mean()
    )

    rows = []
    y0_values = []

    for sid in SENSOR_IDS:
        station = h[sid].to_numpy()
        recent = station[-24:][::-1]
        y0 = max(float(station[-1]), 0.0)

        mean_24 = station[-24:].mean()
        mean_48 = station[-48:].mean()
        mean_168 = station.mean()
        std_24 = station[-24:].std()
        std_168 = station.std()
        change_24 = y0 - mean_24
        change_168 = y0 - mean_168
        station_trend_24h = (
            station[-24:].mean() - station[-48:-24].mean()
        )

        neighbour_ids = NEIGHBOURS[sid]
        neighbour_now_values = current[neighbour_ids].to_numpy(dtype=float)
        neighbour_history = h[neighbour_ids].to_numpy(dtype=float)

        neighbor_now = neighbour_now_values.mean()
        neighbor_mean_24 = neighbour_history[-24:].mean()
        neighbor_mean_168 = neighbour_history.mean()
        station_neighbor_diff = y0 - neighbor_now
        neighbor_std_now = neighbour_now_values.std()

        log_y0 = np.log1p(y0)
        log_m24 = np.log1p(max(mean_24, 0.0))
        log_m168 = np.log1p(max(mean_168, 0.0))
        log_ratio_nbr = log_y0 - np.log1p(max(neighbor_now, 0.0))
        log_ratio_net = log_y0 - np.log1p(max(network_now, 0.0))
        log_ratio_m24 = log_y0 - log_m24
        sqrt_y0 = np.sqrt(y0)
        sqrt_net = np.sqrt(max(network_now, 0.0))

        row = {f"history_{i}": v for i, v in enumerate(recent)}
        row.update({
            "mean_24": mean_24,
            "mean_48": mean_48,
            "mean_168": mean_168,
            "std_24": std_24,
            "std_168": std_168,
            "change_24": change_24,
            "change_168": change_168,
            "station_trend_24h": station_trend_24h,
            "neighbor_now": neighbor_now,
            "neighbor_mean_24": neighbor_mean_24,
            "neighbor_mean_168": neighbor_mean_168,
            "station_neighbor_diff": station_neighbor_diff,
            "neighbor_std_now": neighbor_std_now,
            "network_now": network_now,
            "network_mean_24": network_mean_24,
            "network_mean_168": network_mean_168,
            "network_std": network_std,
            "network_trend_24h": network_trend_24h,
            "log_y0": log_y0,
            "log_m24": log_m24,
            "log_m168": log_m168,
            "log_ratio_nbr": log_ratio_nbr,
            "log_ratio_net": log_ratio_net,
            "log_ratio_m24": log_ratio_m24,
            "sqrt_y0": sqrt_y0,
            "sqrt_net": sqrt_net,
        })

        rows.append(row)
        y0_values.append(y0)

    X = pd.DataFrame(rows, columns=FEATURE_NAMES)
    residual = MODEL.predict(X)
    prediction = np.maximum(np.asarray(y0_values) + residual, 0.0)

    return pd.Series(prediction, index=SENSOR_IDS, name="pm25_forecast")
