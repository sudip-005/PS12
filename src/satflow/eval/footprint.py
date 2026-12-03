"""Verify same-day spatial holdouts for a checkpoint with known native-grid coverage."""
import json
from pathlib import Path

import numpy as np


def describe_grid(frame):
    dataset = frame.dataset
    mapping = frame.attrs.get("grid_mapping")
    if frame.dims != ("y","x") or mapping not in dataset.coords:
        raise ValueError("Spatial holdout requires known native projection coordinates")
    bounds = {}
    for key in ("x","y"):
        axis = dataset[key]
        steps = np.diff(axis.values.astype("float64"))
        if (axis.dims != (key,) or axis.attrs.get("units") != "rad" or not steps.size or
                not np.isfinite(steps).all() or steps[0] == 0 or
                not np.allclose(steps, steps[0], rtol=.002)):
            raise ValueError("Expected regular ABI scan-angle axes")
        margin = float(np.max(np.abs(steps)))/2
        bounds[key] = [float(axis.min())-margin,float(axis.max())+margin]
    projection = {k:v.item() if isinstance(v,np.generic) else v
                  for k,v in dataset[mapping].attrs.items() if k!="long_name"}
    return dict(platform=dataset.attrs.get("platform_ID"),channel=dataset.attrs.get("channel"),
                projection=projection,bounds=bounds)


def verify_spatial_holdout(frame, model):
    path = Path(__file__).resolve().parents[1]/"models"/"goes19_footprint.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if model.provenance["checkpoint_sha256"] != record["checkpoint_sha256"]:
        raise ValueError("No verified training footprint for this checkpoint")
    grid = describe_grid(frame)
    if any(grid[k]!=record[k] for k in ("platform","channel","projection")):
        raise ValueError("Cannot compare different native-grid coordinate systems")
    for dimension in ("x","y"):
        lo,hi = grid["bounds"][dimension]
        train_lo,train_hi = record["bounds"][dimension]
        if hi < train_lo or lo > train_hi:
            return
    raise ValueError("Evaluation footprint overlaps the training region")
