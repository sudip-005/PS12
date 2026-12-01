"""Manage named, independently scored observation sequences using a split manifest."""
import csv
import json
from pathlib import Path
import re

import numpy as np

from satflow.workflows import benchmark, observations, paths_in, triplets


def read_manifest(path):
    path = Path(path)
    entries = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    for event in entries:
        name, split = event["name"], event["split"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or split not in ("train","validation","test"):
            raise ValueError("Invalid event name or split")
        if (split,name) in seen:
            raise ValueError("Duplicate event in split")
        seen.add((split,name))
        event["folder"] = path.parent/event["folder"]
    return entries


def require_kelvin(frame):
    if str(frame.attrs.get("units","")).strip().lower() not in ("k","kelvin","kelvins"):
        raise ValueError("The neural models require brightness temperature in Kelvin")


def train_from_manifest(manifest, checkpoint, epochs):
    from satflow.models.motion import motion_features, train_motion
    records = {"train":[], "validation":[]}
    intervals = {"train":[], "validation":[]}
    times, domains = [], set()
    for event in read_manifest(manifest):
        split = event["split"]
        if split == "test":
            continue
        frames = observations(paths_in(event["folder"]))
        require_kelvin(frames[0])
        domains.add(str(frames[0].dataset.attrs.get("platform_ID","unspecified")))
        times.extend(f.time for f in frames)
        intervals[split].append((frames[0].time,frames[-1].time))
        for a,g,b,t in triplets(frames,event["minutes"]):
            records[split].append((motion_features(a.array,b.array,t),g.array))
    if any(max(x,u)<=min(y,v) for x,y in intervals["train"] for u,v in intervals["validation"]):
        raise ValueError("Training and validation time blocks overlap")
    history = train_motion(records["train"],records["validation"],checkpoint,epochs,times,", ".join(sorted(domains)))
    print(json.dumps(history,indent=2))


def evaluate_manifest(manifest, output, checkpoint=None, same_day=False):
    output = Path(output)
    rows = []
    for event in read_manifest(manifest):
        if event["split"]!="test":
            continue
        frames = observations(paths_in(event["folder"]))
        folder = output/event["name"]
        benchmark(frames, folder, None, event["minutes"], 160., same_day, checkpoint)
        with (folder/"metrics.csv").open(encoding="utf-8", newline="") as stream:
            rows.extend(dict(event=event["name"],**r) for r in csv.DictReader(stream))
    if not rows:
        raise ValueError("Study needs at least one test sequence")
    write_csv(output/"all_frames.csv", rows)
    by_event = []
    for event in sorted({r["event"] for r in rows}):
        for method in sorted({r["method"] for r in rows}):
            subset = [r for r in rows if r["event"]==event and r["method"]==method]
            scores = {}
            for key in ("mae","mse","psnr","ssim","p95_absolute_error","cold_cloud_iou_235K",
                        "cold_cloud_centroid_error_px","gradient_magnitude_error","model_coverage"):
                values = [float(r[key]) for r in subset if r.get(key)]
                scores[key] = float(np.mean(values)) if values else None
            by_event.append(dict(event=event,method=method,frames=len(subset),**scores))
    write_csv(output/"by_event.csv",by_event)
    summary=[]
    for method in sorted({r["method"] for r in rows}):
        subset=[r for r in by_event if r["method"]==method]
        worst=max(subset,key=lambda r:r["mae"])
        wins=sum(r["mae"]==min(s["mae"] for s in by_event if s["event"]==r["event"]) for r in subset)
        summary.append(dict(method=method,events=len(subset),lowest_mae_events=wins,
                            mean_event_mae_K=float(np.mean([r["mae"] for r in subset])),
                            worst_event=worst["event"],worst_event_mae_K=worst["mae"]))
    write_csv(output/"summary.csv",summary)
    return summary


def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
