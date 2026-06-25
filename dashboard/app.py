from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from satflow.data.nc_io import open_satellite_frame
from satflow.data.preprocessing import normalize_pair, robust_normalize
from satflow.eval.metrics import compute_metrics
from satflow.models.baselines import linear_interpolate, optical_flow_interpolate


st.set_page_config(page_title="SatFlow-Interp", layout="wide")
st.title("SatFlow-Interp")
st.caption("AI-ready optical-flow frame interpolation for thermal infrared satellite imagery")

frame_a_file = st.file_uploader("Frame A (.nc)", type=["nc", "h5", "hdf5"], key="frame_a")
frame_b_file = st.file_uploader("Frame B (.nc)", type=["nc", "h5", "hdf5"], key="frame_b")
target_file = st.file_uploader("Optional ground truth midpoint (.nc)", type=["nc", "h5", "hdf5"], key="target")

method = st.selectbox("Interpolation method", ["flow", "linear"])
t = st.slider("Midpoint fraction", 0.05, 0.95, 0.5, 0.05)


def _load_uploaded(uploaded_file):
    temp_path = ROOT / "outputs" / "uploads" / uploaded_file.name
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.write_bytes(uploaded_file.getvalue())
    return open_satellite_frame(temp_path)


def _show_image(title: str, image: np.ndarray):
    st.subheader(title)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image, cmap="gray")
    ax.axis("off")
    st.pyplot(fig, clear_figure=True)


if frame_a_file and frame_b_file:
    frame_a = _load_uploaded(frame_a_file)
    frame_b = _load_uploaded(frame_b_file)

    norm_a, norm_b, _ = normalize_pair(frame_a.array, frame_b.array)
    if method == "flow":
        prediction = optical_flow_interpolate(norm_a, norm_b, t=t)
    else:
        prediction = linear_interpolate(norm_a, norm_b, t=t)

    cols = st.columns(3)
    with cols[0]:
        _show_image("Frame A", norm_a)
    with cols[1]:
        _show_image("Interpolated", prediction)
    with cols[2]:
        _show_image("Frame B", norm_b)

    if target_file:
        target = _load_uploaded(target_file)
        target_norm, _ = robust_normalize(target.array)
        metrics = compute_metrics(prediction, target_norm, data_range=1.0)
        diff = np.abs(prediction - target_norm)

        st.subheader("Metrics")
        st.dataframe(metrics, use_container_width=True)

        cols = st.columns(2)
        with cols[0]:
            _show_image("Ground Truth", target_norm)
        with cols[1]:
            _show_image("Absolute Error", diff)
else:
    st.info("Upload two satellite frames to generate an interpolated midpoint.")

