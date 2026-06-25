from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from satflow.data.nc_io import open_satellite_frame, save_interpolated_frame
from satflow.data.preprocessing import denormalize, normalize_pair, robust_normalize
from satflow.eval.metrics import compute_metrics
from satflow.models.baselines import linear_interpolate, optical_flow_interpolate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="satflow", description="Satellite frame interpolation toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    interpolate = subparsers.add_parser("interpolate", help="Interpolate between two NetCDF frames")
    interpolate.add_argument("--frame-a", required=True)
    interpolate.add_argument("--frame-b", required=True)
    interpolate.add_argument("--output", required=True)
    interpolate.add_argument("--variable", default=None)
    interpolate.add_argument("--method", choices=["linear", "flow"], default="flow")
    interpolate.add_argument("--t", type=float, default=0.5)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a predicted frame against ground truth")
    evaluate.add_argument("--prediction", required=True)
    evaluate.add_argument("--target", required=True)
    evaluate.add_argument("--variable", default=None)
    evaluate.add_argument("--json-output", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "interpolate":
        return run_interpolate(args)
    if args.command == "evaluate":
        return run_evaluate(args)
    parser.error(f"Unknown command {args.command}")
    return 2


def run_interpolate(args: argparse.Namespace) -> int:
    frame_a = open_satellite_frame(args.frame_a, variable=args.variable)
    frame_b = open_satellite_frame(args.frame_b, variable=args.variable)

    if frame_a.array.shape != frame_b.array.shape:
        raise ValueError(f"Input frame shapes differ: {frame_a.array.shape} != {frame_b.array.shape}")

    norm_a, norm_b, scale = normalize_pair(frame_a.array, frame_b.array)
    if args.method == "linear":
        normalized_mid = linear_interpolate(norm_a, norm_b, t=args.t)
    else:
        normalized_mid = optical_flow_interpolate(norm_a, norm_b, t=args.t)

    output = denormalize(normalized_mid, scale)
    save_interpolated_frame(args.output, output, template=frame_a, method=args.method, midpoint_fraction=args.t)
    print(f"Saved interpolated frame to {Path(args.output)}")
    return 0


def run_evaluate(args: argparse.Namespace) -> int:
    prediction = open_satellite_frame(args.prediction, variable=args.variable)
    target = open_satellite_frame(args.target, variable=args.variable)
    pred_norm, _ = robust_normalize(prediction.array)
    target_norm, _ = robust_normalize(target.array)
    metrics = compute_metrics(pred_norm, target_norm, data_range=1.0)

    text = json.dumps(metrics, indent=2)
    print(text)
    if args.json_output:
        output = Path(args.json_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

