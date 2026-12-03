import csv
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageDraw

from satflow.data.nc_io import open_satellite_frame, check_grid, pair_time, save_interpolated_frame
from satflow.eval.metrics import compute_metrics
from satflow.models.baselines import optical_flow_interpolate, linear_interpolate


def predictor(method,checkpoint=None):
    if method == "motion":
        from satflow.models.motion import MotionInterpolator
        path = Path(checkpoint) if checkpoint else Path(__file__).with_name("models")/"goes19_motion.pt"
        if not path.is_file():
            raise ValueError("Motion correction requires a trained checkpoint from satflow train-motion")
        return MotionInterpolator(path)
    if method in ("learned", "symmetric"):
        from satflow.models.refinement import LearnedInterpolator
        return LearnedInterpolator(checkpoint or Path(__file__).with_name("models")/"goes19_blend.pt",
                                   symmetric=method=="symmetric")
    return {"linear":linear_interpolate, "flow":optical_flow_interpolate,
            "persistence":lambda a,b,t:a.copy()}[method]


def observations(paths):
    frames = [open_satellite_frame(p) for p in paths]
    if len(frames)<2 or any(f.time is None for f in frames):
        raise ValueError("Provide at least two timestamped observations")
    frames.sort(key=lambda f:f.time)
    for a,b in zip(frames,frames[1:]):
        pair_time(a,b,.5)
    return frames


def paths_in(folder):
    paths = [p for p in Path(folder).iterdir() if p.suffix.lower() in {".nc",".h5",".hdf5"} and p.is_file()]
    return paths


def triplets(frames,minutes):
    if minutes <= 0:
        raise ValueError("Cadence must be positive")
    for i in range(1,len(frames)-1,2):
        a,g,b = frames[i-1:i+2]
        gaps = [(g.time-a.time)/np.timedelta64(1,"m"),(b.time-g.time)/np.timedelta64(1,"m")]
        if any(abs(gap-minutes)>.5 for gap in gaps):
            raise ValueError("Missing scan or unexpected reference cadence")
        yield a,g,b,float((g.time-a.time)/(b.time-a.time))


def panel(arr,title,scale):
    finite = np.isfinite(arr)
    gray = (np.clip((np.where(finite,arr,scale[0])-scale[0])/(scale[1]-scale[0]),0,1)*255).astype('uint8')
    img = Image.fromarray(gray).convert("RGB")
    img.thumbnail((360,360))
    canvas = Image.new("RGB",(max(img.width,180),img.height+22))
    canvas.paste(img,(0,22))
    ImageDraw.Draw(canvas).text((4,4),title,fill="white")
    return canvas


def sequence(frames,folder,method,checkpoint,parts,minutes,with_reference=False):
    if parts<2 or minutes<=0:
        raise ValueError("Expected at least two subdivisions and positive input cadence")
    if with_reference and (parts!=2 or len(frames)%2!=1):
        raise ValueError("Reference mode requires 2 subdivisions and alternating endpoints/references")
    anchors = frames[::2] if with_reference else frames
    if len(anchors)<2:
        raise ValueError("At least two endpoints required")
    for a,b in zip(anchors,anchors[1:]):
        if abs((b.time-a.time)/np.timedelta64(1,"m")-minutes)>.5:
            raise ValueError("Unexpected endpoint interval")
    folder = Path(folder)
    if method in ("learned","symmetric","motion"):
        from satflow.study import require_kelvin
        require_kelvin(anchors[0])
    model = predictor(method,checkpoint)
    # Preview uses a single thermal scale across all panels and times.
    # Copy the small sample so a long on-disk series can release each full scan.
    samples = np.concatenate([f.array.ravel()[::max(1,f.array.size//10000)].copy() for f in anchors])
    finite = samples[np.isfinite(samples)]
    if not finite.size:
        raise ValueError("No valid endpoint pixels")
    lo,hi = np.percentile(finite,[1,99])
    scale = lo,max(hi,lo+1)
    images = []
    def add(dt, observed, reconstructed, reference, label):
        pictures = [panel(observed,"Latest observation",scale),panel(reconstructed,label,scale)]
        if reference is not None:
            pictures.append(panel(reference,"Ground truth",scale))
        strip = Image.new("RGB",(sum(p.width for p in pictures),pictures[0].height+22))
        ImageDraw.Draw(strip).text((4,4),str(dt.astype('datetime64[s]'))+" UTC",fill="white")
        x=0
        for pic in pictures:
            strip.paste(pic,(x,22))
            x+=pic.width
        images.append(strip)
    input_paths = {f.path for f in frames}
    for i,(a,b) in enumerate(zip(anchors,anchors[1:])):
        add(a.time,a.array,a.array,a.array if with_reference else None,"Observed")
        for j in range(1,parts):
            t = j/parts
            ref = frames[2*i+1] if with_reference else None
            if ref:
                if abs((ref.time-pair_time(a,b,.5))/np.timedelta64(1,"s"))>30:
                    raise ValueError("Reference falls outside midpoint tolerance")
                t = float((ref.time-a.time)/(b.time-a.time))
            dt = pair_time(a,b,t)
            out = model(a.array,b.array,t)
            filename = np.datetime_as_string(dt,unit="ms").replace(":","")+".nc"
            if (folder/filename).resolve() in input_paths:
                raise ValueError("Output collides with input sequence")
            save_interpolated_frame(folder/filename,out,a,b,method,t,getattr(model,"provenance",{}))
            add(dt,a.array,out,ref.array if ref else None,"Generated: "+method)
    b=anchors[-1]
    add(b.time,b.array,b.array,b.array if with_reference else None,"Observed")
    images[0].save(folder/"comparison.gif",save_all=True,append_images=images[1:],duration=550,loop=0)


def benchmark(frames,folder,checkpoint,minutes,data_range,same_day_holdout=False,motion_checkpoint=None,
              spatial_holdout=False):
    from satflow.study import require_kelvin
    from satflow.eval.diagnostics import save_diagnostic
    require_kelvin(frames[0])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    models = {m:predictor(m,checkpoint) for m in ("persistence","linear","flow","learned","symmetric")}
    if motion_checkpoint or (not spatial_holdout and (Path(__file__).with_name("models")/"goes19_motion.pt").is_file()):
        models["motion"] = predictor("motion",motion_checkpoint)
    candidate = "motion" if "motion" in models else "symmetric"
    if spatial_holdout and same_day_holdout:
        raise ValueError("Choose one holdout protocol per evaluation")
    if spatial_holdout:
        from satflow.eval.footprint import verify_spatial_holdout
        for f in frames:
            for neural in (m for m in models.values() if hasattr(m,"days")):
                verify_spatial_holdout(f,neural)
    # The packaged GOES checkpoints can be assessed on INSAT on any date.
    # For other or mixed training domains, retain the date overlap checks.
    platform = str(frames[0].dataset.attrs.get("platform_ID", "unspecified"))
    def goes_to_insat(model):
        return (platform.upper().replace("-", "") in {"INSAT3DS","INSAT3DR","3S","3R","3SIMG","3RIMG"}
                and model.provenance["training_domain"] == "G19")

    neural_models = [model for model in models.values() if hasattr(model, "days")]
    rows = []
    diagnostics = []
    for a,g,b,t in triplets(frames,minutes):
        if any(frame.is_generated for frame in (a,g,b)):
            raise ValueError("Benchmark inputs must be original observations")
        dates = {str(f.time.astype("datetime64[D]")) for f in (a,g,b)}
        for neural in neural_models:
            if spatial_holdout or goes_to_insat(neural) or not dates & neural.days:
                continue
            times = neural.times
            gap = np.timedelta64(60,"m")
            if not same_day_holdout or not times or not (b.time <= min(times)-gap or a.time >= max(times)+gap):
                raise ValueError("Evaluation day overlaps training or lies inside the one-hour embargo")
        predictions = {name:model(a.array,b.array,t) for name,model in models.items()}
        # Use identical spatial support for comparison and also report each model's coverage.
        common = np.logical_and.reduce([np.isfinite(x) for x in predictions.values()])
        for name,pred in predictions.items():
            metrics = compute_metrics(np.where(common,pred,np.nan),g.array,data_range)
            coverage = np.isfinite(pred[np.isfinite(g.array)]).mean()
            if str(g.attrs.get("units","")).lower() in {"k","kelvin"}:
                support = common & np.isfinite(g.array)
                cold_pred = (pred <= 235) & support
                cold_truth = (g.array <= 235) & support
                union = np.count_nonzero(cold_pred | cold_truth)
                metrics["cold_cloud_iou_235K"] = np.count_nonzero(cold_pred & cold_truth)/union if union else None
                offset = None
                if cold_pred.any() and cold_truth.any():
                    offset = float(np.linalg.norm(np.argwhere(cold_pred).mean(axis=0)-np.argwhere(cold_truth).mean(axis=0)))
                metrics["cold_cloud_centroid_error_px"] = offset
            rows.append(dict(time=str(g.time),method=name,source_a=a.path.name,reference=g.path.name,
                             source_b=b.path.name,units=g.attrs.get("units","unknown"),
                             model_coverage=float(coverage),**metrics))
        name = f"error-{len(diagnostics):03}.png"
        save_diagnostic(folder/name, g.array, predictions["flow"], predictions[candidate], str(g.time),candidate)
        diagnostics.append(name)
    if not rows:
        raise ValueError("At least one complete triplet required")
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig = Figure(figsize=(9,8), layout="constrained")
    axes = fig.subplots(3,1)
    for ax,k in zip(axes,("mae","ssim","gradient_magnitude_error")):
        for name in models:
            series = [r for r in rows if r["method"]==name]
            ax.plot([r["time"][11:19] for r in series],[r[k] for r in series],".-",label=name)
        ax.set_ylabel(k)
    axes[0].legend()
    axes[-1].set_xlabel("Held-out observation time (UTC)")
    fig.savefig(folder/"scores.png")
    from html import escape
    header = "<tr><th>Method</th><th>Mean MAE</th><th>Mean MSE</th><th>Mean SSIM</th></tr>"
    body = []
    for name in models:
        cells = []
        for key in ("mae","mse","ssim"):
            values = [r[key] for r in rows if r["method"]==name and r[key] is not None]
            cells.append(f"{np.mean(values):.5g}" if values else "Unavailable")
        body.append("<tr><td>"+"</td><td>".join([name,*cells])+"</td></tr>")
    if spatial_holdout:
        split = "disjoint native-grid regions (dates may overlap)"
    elif all(goes_to_insat(m) for m in neural_models):
        split = "GOES-19 training and INSAT withheld observations"
    else:
        split = "same-day temporal block with one-hour embargo" if same_day_holdout else "disjoint training dates for same-platform models"
    (folder/"report.html").write_text(f"<meta charset=utf-8><title>SatFlow validation</title><h1>SatFlow validation</h1>"
        f"<p>Platform: {escape(str(frames[0].dataset.attrs.get('platform_ID','unspecified')))}. "
        f"Split: {split}. Held-out times: {len(rows)//len(models)}. Source units: {escape(str(rows[0]['units']))}. "
        f"PSNR/SSIM range: {data_range}. Scores use jointly valid pixels. "
        f"Checkpoint domain: {escape(models['learned'].provenance['training_domain'])}.</p>"
        f"<table>{header}{''.join(body)}</table><img src='scores.png' alt='Scores over time'>"
        + "".join(f"<figure><img loading='lazy' src='{name}' width='100%'></figure>" for name in diagnostics)
        + "<p><a href='metrics.csv'>Per-frame scores and coverage</a></p>",encoding="utf-8")
