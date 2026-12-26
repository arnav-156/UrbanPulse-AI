"""Map layers and colour scales shared by the dashboard. Pure functions, no Streamlit."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk

from .geo import GEOJSON

SURFACE, INK, MUTED = "#191919", "#efefef", "#9c9c9c"
PREDICTED, ACTUAL, BASELINE = "#338ced", "#e76624", "#00a888"
# One hue, dark (near zero) to light (high) on the dark surface.
SEQUENTIAL = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
DIVERGING = ["#338ced", "#383838", "#eb6263"]  # over-forecast, neutral, under-forecast
MODES = ("Predicted", "Actual", "Predicted beside actual", "Error (actual - predicted)")


def _rgb(hexes: list[str]) -> np.ndarray:
    return np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in hexes], float)


def colour_scale(values: np.ndarray, lo: float, hi: float, stops: list[str]) -> list[list[int]]:
    """Linear interpolation through ``stops``; NaN becomes grey."""
    v = np.asarray(values, float)
    t = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1)
    t = np.where(np.isnan(t), 0, t)
    grid, table = np.linspace(0, 1, len(stops)), _rgb(stops)
    rgb = np.stack([np.interp(t, grid, table[:, c]) for c in range(3)], axis=1)
    rgb[np.isnan(v)] = 90
    return rgb.round().astype(int).tolist()


def load_geojson(path: Path = GEOJSON) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def demand_map(frame: pd.DataFrame, geojson: dict, mode: str, vmax: float) -> pdk.Deck:
    """3D map with one bar per zone (two when comparing).

    ``frame`` needs zone, name, lat, lon, predicted, actual (NaN when unobserved). ``vmax`` fixes
    height and colour so that different times can be compared by eye.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown map mode {mode!r}")
    f = frame.copy()
    f["error"] = f["actual"] - f["predicted"]
    for c in ("predicted", "actual", "error"):
        f[f"{c}_label"] = [("not observed" if np.isnan(v) else f"{v:.1f}") for v in f[c]]
    bars = []
    if mode == "Predicted beside actual":
        for col, dx, colour in (("predicted", -0.0011, PREDICTED), ("actual", 0.0011, ACTUAL)):
            b = f.assign(lon=f["lon"] + dx, height=f[col].fillna(0))
            b["colour"] = [_rgb([colour])[0].astype(int).tolist()] * len(b)
            bars.append(b)
    elif mode.startswith("Error"):
        lim = max(vmax / 4, 1.0)
        b = f.assign(height=f["error"].abs().fillna(0) * 3)  # errors are small: 3x the scale
        b["colour"] = colour_scale(f["error"].to_numpy(), -lim, lim, DIVERGING)
        bars.append(b)
    else:
        col = mode.lower()
        b = f.assign(height=f[col].fillna(0))
        b["colour"] = colour_scale(f[col].to_numpy(), 0, vmax, SEQUENTIAL)
        bars.append(b)
    keep = ["name", "zone", "lat", "lon", "height", "colour",
            "predicted_label", "actual_label", "error_label"]  # fmt: skip
    layers = [
        pdk.Layer(
            "GeoJsonLayer", geojson, stroked=True, filled=True, line_width_min_pixels=1,
            get_fill_color=[51, 140, 237, 40], get_line_color=[205, 205, 205, 255],
        ),
        *(
            pdk.Layer(
                "ColumnLayer", b[keep].to_dict("records"), get_position="[lon, lat]",
                get_elevation="height", get_fill_color="colour", radius=95, disk_resolution=16,
                elevation_scale=3500 / max(vmax, 1), pickable=True, auto_highlight=True,
            )
            for b in bars
        ),
    ]  # fmt: skip
    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=40.776, longitude=-73.972, zoom=11.0, pitch=48, bearing=29
        ),
        map_provider="carto",
        map_style="dark",
        tooltip={
            "html": "<b>{name}</b> (zone {zone})<br>Predicted {predicted_label}<br>"
            "Actual {actual_label}<br>Error {error_label}",
            "style": {"backgroundColor": SURFACE, "color": INK, "fontSize": "13px"},
        },
    )
