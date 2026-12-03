from __future__ import annotations

import os
import sys
import io
import json
from zipfile import ZipFile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

import satflow
from satflow.data.nc_io import open_satellite_frame, pair_time, check_grid, save_interpolated_frame
from satflow.workflows import sequence, predictor, observations, paths_in, benchmark
from satflow.demo import write_demo
from satflow.insat import run_insat
from satflow.study import require_kelvin

from satflow.eval.metrics import compute_metrics



@st.cache_data(max_entries=6)
def read_upload(contents, name):
    with TemporaryDirectory() as folder:
        path = Path(folder) / Path(name).name
        path.write_bytes(contents)
        return open_satellite_frame(path)


def synthetic_scene(fraction):
    y, x = np.mgrid[-1:1:180j, -1.6:1.6:288j]
    x = x - .46 * (fraction - .5)
    y = y + .24 * (fraction - .5)
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    bands = .5 + .5 * np.cos(3 * angle + 9 * radius)
    cloud = np.exp(-2.9 * radius**2) * (.42 + .58 * bands)
    eye = 1 - np.exp(-210 * radius**2)
    return (290 - 63 * cloud * eye + 2 * np.sin(4*x + y)).astype("float32")


def render(fig, height, key):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#111a29",
                      plot_bgcolor="#111a29", margin=dict(l=8, r=10, t=10, b=10),
                      height=height, font=dict(color="#cbd6e7"))
    st.plotly_chart(fig, key=key, width="stretch", theme=None,
                    config={"displaylogo": False, "scrollZoom": False})


def image_map(label, array, palette):
    st.markdown(f"**{label}**")
    step = max(1, int(np.ceil(max(array.shape) / 600)))
    fig = go.Figure(go.Heatmap(z=array[::step, ::step], x0=0, dx=step, y0=0, dy=step,
                               zmin=0, zmax=1, colorscale=palette, showscale=False,
                               hovertemplate="Column %{x} · Row %{y}<br>Level %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", visible=False, scaleanchor="x")
    fig.update_xaxes(visible=False, constrain="domain")
    render(fig, 220, label)


st.set_page_config(page_title="SatFlow | Interpolation studio", layout="wide")
st.markdown(Path(__file__).with_name("theme.html").read_text(encoding="utf-8"), unsafe_allow_html=True)
with st.sidebar:
    st.title("SatFlow")
    st.caption("ISRO PS12  /  Thermal imaging")
    st.subheader("Frame controls")
    source = st.radio("Data source", ["INSAT series", "Upload observations", "Sequence playback", "Synthetic demo"])
    uploads = []
    if source == "Upload observations":
        for label in ["Frame A", "Frame B", "Ground truth midpoint (optional)"]:
            uploads.append(st.file_uploader(label, type=["nc", "h5", "hdf5"]))
    methods = ["Symmetric learned blend", "Learned blend", "Optical flow", "Linear blend"]
    motion_path = os.environ.get("SATFLOW_MOTION_CHECKPOINT",
                                 str(Path(satflow.__file__).parent/"models/goes19_motion.pt"))
    if Path(motion_path).is_file():
        methods.append("Motion correction")
    method = st.selectbox("Interpolation method", methods)
    pair_view = source in {"Upload observations", "Synthetic demo"}
    if pair_view:
        t = st.slider("Interpolation fraction", .05, .95, .5, .05,
                      help="Frame A is at 0.00 and frame B is at 1.00.")
        palette = st.selectbox("Intensity palette", ["Viridis", "Inferno", "Cividis", "Greys"])
        st.caption("Maps share the input pair's 1st to 99th percentile intensity scale.")

st.markdown(f"""
<section class="hero"><div class="orbit" aria-hidden="true"><i></i><b></b></div>
<div class="kicker">ISRO PS12 &nbsp;/&nbsp; Thermal infrared</div>
<h1>Interpolation <span>studio</span></h1>
<p>Reconstruct the interval between satellite frames and inspect the signal pixel by pixel.</p>
<span class="badge">{source}</span><span class="badge">{method}</span>
</section>""", unsafe_allow_html=True)

method_key = {"Optical flow":"flow", "Linear blend":"linear", "Learned blend":"learned",
              "Symmetric learned blend":"symmetric","Motion correction":"motion"}[method]
checkpoint = os.environ.get("SATFLOW_CHECKPOINT")
selected_checkpoint = motion_path if method_key=="motion" else checkpoint
try:
    model = predictor(method_key,selected_checkpoint)
except (ValueError, OSError, KeyError, RuntimeError) as error:
    st.error(f"Could not load the selected model. {error}")
    st.stop()
if method_key in ("learned","motion","symmetric"):
    st.caption("Checkpoint training data: " + model.provenance["training_domain"])

if source == "INSAT series":
    st.subheader("INSAT TIR1 time series")
    local_dir = os.environ.get("SATFLOW_INSAT_DIR")
    use_local = local_dir and st.radio("Observation source", ["Configured folder", "Upload files"],
                                       horizontal=True) == "Configured folder"
    local_paths, files = [], []
    if use_local:
        try:
            local_paths = sorted(paths_in(local_dir))
            st.caption(f"{len(local_paths)} observations in {Path(local_dir).name}")
        except OSError as error:
            st.error(f"Could not read the configured INSAT folder. {error}")
            st.stop()
    else:
        files = st.file_uploader("Consecutive 30-minute TIR1 observations", type=["nc","h5","hdf5"],
                                 accept_multiple_files=True, key="insat-files")
    count = len(local_paths) + len(files)
    st.caption("Supply two or more consecutive observations. For long full-disk series, use the CLI to write results directly to disk.")
    minutes = st.radio("Output interval (minutes)",[15,7.5],horizontal=True)
    validate = st.checkbox("Score withheld 30-minute observations", value=True, disabled=count < 3,
                           help="Requires three scans. Reconstructs the middle observation from endpoints one hour apart.")
    radius = None
    if st.checkbox("Register different navigation grids"):
        radius = st.number_input("Maximum nearest-neighbour distance (km)", min_value=.1,value=4.)
    region = None
    if st.checkbox("Process a crop"):
        region = [col.number_input(label,min_value=minimum,value=default)
                  for col,label,minimum,default in zip(st.columns(4),["Row","Column","Height","Width"],
                                                      [0,0,2,2],[0,0,256,256])]
    try:
        inputs = ([(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in local_paths]
                  if use_local else [(file.name, file.file_id) for file in files])
    except OSError as error:
        st.error(f"The observation folder changed. {error}")
        st.stop()
    selection = (inputs, minutes, method_key, selected_checkpoint, region, radius, validate)
    if st.session_state.get("insat_selection") != selection:
        st.session_state.pop("insat_result", None)
    if st.button("Process INSAT series",disabled=count<2):
        try:
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = list(local_paths)
                for index,file in enumerate(files):
                    path = root/str(index)/Path(file.name).name
                    path.parent.mkdir()
                    path.write_bytes(file.getbuffer())
                    paths.append(path)
                with st.spinner("Processing thermal observations"):
                    result = run_insat(paths,root/"runs",parts=2 if minutes==15 else 4,method=method_key,
                                       checkpoint=selected_checkpoint,roi=region,radius_km=radius,validate=validate)
                archive = io.BytesIO()
                with ZipFile(archive,"w") as z:
                    for artifact in sorted(result.rglob("*")):
                        if artifact.is_file():
                            z.write(artifact, artifact.relative_to(result))
                st.session_state["insat_result"] = archive.getvalue()
                st.session_state["insat_selection"] = selection
        except (ValueError,OSError,KeyError,RuntimeError) as error:
            st.error(str(error))
    if "insat_result" in st.session_state:
        package = st.session_state["insat_result"]
        with ZipFile(io.BytesIO(package)) as run:
            manifest = json.loads(run.read("manifest.json"))
            st.success(f"{len(manifest['generated'])} generated frames at {minutes:g}-minute nominal cadence.")
            st.image(run.read("sequence/comparison.gif"))
            if manifest["withheld_reference_count"]:
                st.caption("Withheld 30-minute observations reconstructed from 60-minute endpoints")
                st.image(run.read("withheld/scores.png"))
        st.download_button("Download INSAT run",package,"insat-run.zip",on_click="ignore")
    st.stop()

if source == "Sequence playback":
    playback_source = st.radio("Sequence source",["GOES-19 example","Synthetic demo","Upload files"])
    use_demo = playback_source != "Upload files"
    files = [] if use_demo else st.file_uploader("Dated observations", type=["nc","h5","hdf5"], accept_multiple_files=True)
    refs = st.checkbox("Alternating files are ground truth", value=use_demo)
    minutes = st.number_input("Endpoint interval (minutes)",min_value=1,value=20 if use_demo else 30)
    parts = 2 if refs else st.radio("Subdivisions",[2,4],horizontal=True)
    same_day = refs and st.checkbox('Evaluate same-day temporal holdout (one-hour training embargo)',value=playback_source=="GOES-19 example")
    if st.button("Generate time-lapse",disabled=not use_demo and len(files)<2):
        try:
            with TemporaryDirectory() as tmp:
                base = Path(tmp)
                if playback_source == "GOES-19 example":
                    paths = paths_in(ROOT/"examples"/"goes19")
                elif use_demo:
                    write_demo(base/"inputs")
                    paths = paths_in(base/"inputs")
                else:
                    paths = []
                    for i,file in enumerate(files):
                        path = base/str(i)/Path(file.name).name
                        path.parent.mkdir()
                        path.write_bytes(file.getbuffer())
                        paths.append(path)
                frames = observations(paths)
                output = base/"results"
                sequence(frames,output,method_key,selected_checkpoint,parts,minutes,refs)
                if refs:
                    benchmark(frames,output,checkpoint,minutes/2,160.,same_day, motion_path if Path(motion_path).is_file() else None)
                    st.image(str(output/"scores.png"))
                    with st.expander("Where neural interpolation reduces error"):
                        for diagnostic in sorted(output.glob("error-*.png")):
                            st.image(str(diagnostic))
                st.image((output/"comparison.gif").read_bytes())
                archive = io.BytesIO()
                with ZipFile(archive,"w") as zipfile:
                    for path in output.iterdir():
                        zipfile.write(path,path.name)
                st.download_button("Download frames and results",archive.getvalue(),"satflow-results.zip",on_click="ignore")
        except (ValueError,OSError,KeyError,RuntimeError) as exc:
            st.error(str(exc))
    st.stop()

target = None
if source == "Synthetic demo":
    a, b, target = (synthetic_scene(f) for f in (0, 1, t))
    variable = "Synthetic thermal field"
else:
    if not all(uploads[:2]):
        st.info("Choose Frame A and Frame B in the sidebar to open an observation pair.")
        st.stop()
    try:
        loaded = [read_upload(file.getvalue(), file.name) for file in uploads if file]
        fa, fb = loaded[:2]
        when = pair_time(fa,fb,t)
        if method_key in ("learned","motion","symmetric"):
            require_kelvin(fa)
        if len(loaded)==3:
            ref = loaded[2]
            check_grid(fa,ref)
            if when is not None and ref.time == when:
                target = ref.array
            else:
                st.warning("The reference time differs or is unavailable. Sequence playback evaluates scans at their observed times.")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        st.error(f"Could not read the selected frame. {error}")
        st.stop()
    a,b,variable = fa.array,fb.array,fa.variable_name

if a.shape != b.shape:
    st.error(f"Frame grids must match. Frame A is {a.shape} and Frame B is {b.shape}.")
    st.stop()
raw_prediction = model(a,b,t)
if source == "Upload observations":
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"interpolated.nc"
        save_interpolated_frame(path,raw_prediction,fa,fb,method_key,t,getattr(model,"provenance",{}))
        st.download_button("Download interpolated NetCDF",path.read_bytes(),"interpolated.nc")
samples = np.concatenate((a[np.isfinite(a)], b[np.isfinite(b)]))
if not samples.size:
    st.error("No valid endpoint pixels.")
    st.stop()
lo,hi = np.percentile(samples,[1,99])
hi = max(hi,lo+1e-6)
a,b,prediction = (np.clip((v-lo)/(hi-lo),0,1) for v in (a,b,raw_prediction))
height, width = prediction.shape
def mean_level(values):
    finite = values[np.isfinite(values)]
    return f"{finite.mean():.3f}" if finite.size else "Unavailable"

st.subheader("Frame overview")
for col, (label, value) in zip(st.columns(4), [
    ("Frame grid · W × H", f"{width} × {height}"),
    ("Mean prediction", mean_level(prediction)),
    ("Mean |B - A|", mean_level(np.abs(b-a))),
    ("Input scale · raw", f"{lo:.2f} – {hi:.2f}")]):
    col.metric(label, value)
st.caption(f"{variable}  ·  Maps show normalized intensity. Validation uses original values.")

maps, surface, signals, quality = st.tabs(["Frame comparison", "3D surface", "Signal profile", "Validation"])
with maps:
    for col, label, array in zip(st.columns(3), ["Frame A · input", f"Prediction · {t:.2f}", "Frame B · input"],
                                 [a, prediction, b]):
        with col:
            image_map(label, array, palette)
    st.caption("Hover for pixel coordinates and intensity. Drag to zoom and double-click to reset.")
with surface:
    st.subheader("Prediction intensity surface")
    step = max(1, int(np.ceil(max(height, width) / 160)))
    fig = go.Figure(go.Surface(z=prediction[::step, ::step], x=np.arange(0, width, step),
                               y=np.arange(0, height, step), colorscale=palette, cmin=0, cmax=1,
                               colorbar=dict(title="Level")))
    fig.update_layout(scene=dict(xaxis_title="Column", yaxis_title="Row", zaxis_title="Intensity",
                                 zaxis=dict(range=[0, 1]), aspectratio=dict(x=1.4, y=1, z=.55)))
    render(fig, 440, "surface")
    st.caption(f"Drag to orbit. Surface height represents normalized intensity. Display stride is {step} px.")
with signals:
    st.subheader("Cross-frame intensity profile")
    row = st.slider("Scan row (px)", 0, height - 1, height // 2)
    chart = go.Figure()
    for label, array, color in [("Frame A", a, "#55d9c6"), ("Prediction", prediction, "#bc9aff"),
                                ("Frame B", b, "#ffc374")]:
        chart.add_scatter(y=array[row], name=label, mode="lines", line=dict(color=color))
    chart.update_layout(xaxis_title="Column (px)", yaxis_title="Normalized intensity",
                        hovermode="x unified", legend=dict(orientation="h"))
    render(chart, 340, "scan_profile")
with quality:
    st.subheader("Reference validation")
    if target is None:
        st.info("Upload a midpoint reference and select fraction 0.50 to evaluate the reconstruction.")
    elif target.shape != prediction.shape:
        st.warning(f"Reference grid {target.shape} differs from prediction grid {prediction.shape}.")
    else:
        truth = np.clip((target - lo) / (hi - lo), 0, 1)
        if (np.isfinite(target) & np.isfinite(raw_prediction)).any():
            metrics = compute_metrics(raw_prediction, target, data_range=160.)
            st.caption("Scores use physical input units and a fixed PSNR/SSIM range of 160. Maps use display intensities.")
            labels = ["MSE", "MAE", "PSNR (dB)", "SSIM", "Correlation", "Gradient error"]
            for offset in (0, 3):
                for col, label, val in zip(st.columns(3), labels[offset:], list(metrics.values())[offset:]):
                    col.metric(label, f"{val:.4g}" if val is not None else "—")
        else:
            st.info("No jointly valid reference and prediction pixels.")
        for col, label, array in zip(st.columns(2), ["Reference", "Absolute error"],
                                     [truth, np.abs(truth - prediction)]):
            with col:
                image_map(label, array, palette)
