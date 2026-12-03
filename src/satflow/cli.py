import argparse
import json
from pathlib import Path

from satflow.data.nc_io import open_satellite_frame, pair_time, check_grid, save_interpolated_frame
from satflow.eval.metrics import compute_metrics
from satflow.workflows import observations, paths_in, predictor, sequence, benchmark, triplets


def main(argv=None):
    parser = argparse.ArgumentParser(prog="satflow")
    sub = parser.add_subparsers(dest="cmd",required=True)
    dashboard = sub.add_parser("dashboard",help="Launch the satellite interpolation dashboard")
    dashboard.add_argument("--address",default="127.0.0.1")
    dashboard.add_argument("--port",type=int,default=8501)
    pair = sub.add_parser("interpolate")
    for key in ("frame-a","frame-b","output"):
        pair.add_argument("--"+key,required=True)
    pair.add_argument("--variable")
    pair.add_argument('--config',help='Sensor YAML containing preferred_variables')
    pair.add_argument("--t",type=float,default=.5)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--prediction",required=True)
    ev.add_argument("--target",required=True)
    ev.add_argument("--variable")
    ev.add_argument("--json-output")
    seq = sub.add_parser("sequence")
    seq.add_argument("--parts",type=int,choices=[2,4],default=2)
    seq.add_argument("--references",action="store_true")
    bench = sub.add_parser("benchmark")
    bench.add_argument("--motion-checkpoint")
    bench.add_argument("--spatial-holdout",action="store_true",help="Verify disjoint geographic coverage against the released GOES model footprint")
    bench.add_argument('--same-day-holdout',action='store_true',help='Permit same-day scenes at least one hour outside training interval')
    for cmd in (pair,seq):
        cmd.add_argument("--method",choices=["linear","flow","learned","symmetric","motion"],default="flow")
    for cmd in (pair,seq,bench):
        cmd.add_argument("--checkpoint")
    for cmd in (bench,ev):
        cmd.add_argument("--data-range",type=float,default=160.,help="Fixed SSIM/PSNR range in input units")
    train = sub.add_parser("train")
    train.add_argument("--epochs",type=int,default=8)
    for cmd in (seq,bench,train):
        cmd.add_argument("--input",required=True)
        cmd.add_argument("--output",required=True)
        cmd.add_argument("--minutes",type=float,default=30 if cmd is seq else 10)
    demo = sub.add_parser("demo")
    demo.add_argument("--output",required=True)
    fetch = sub.add_parser("fetch-goes")
    fetch.add_argument("--day",required=True)
    fetch.add_argument("--hour",type=int,required=True)
    fetch.add_argument("--roi",type=int,nargs=4,default=[2200,2200,256,256])
    fetch.add_argument("--output",required=True)
    fit_motion = sub.add_parser("train-motion")
    fit_motion.add_argument("--manifest", required=True)
    fit_motion.add_argument("--output", required=True)
    fit_motion.add_argument("--epochs", type=int, default=8)
    study = sub.add_parser("evaluate-study")
    study.add_argument("--manifest",required=True)
    study.add_argument("--output",required=True)
    study.add_argument("--motion-checkpoint")
    study.add_argument("--same-day-holdout",action="store_true")
    insat = sub.add_parser("insat", help="Produce an INSAT time series and withheld-observation report")
    insat.add_argument("--input", required=True, help="Directory of consecutive TIR1 files")
    insat.add_argument("--output", required=True, help="Parent directory for completed runs")
    insat.add_argument("--parts", type=int, choices=(2,4), default=2)
    insat.add_argument("--method", choices=("learned","symmetric","flow","linear","motion"), default="symmetric")
    insat.add_argument("--checkpoint")
    insat.add_argument("--roi", nargs=4, type=int, metavar=("ROW","COLUMN","HEIGHT","WIDTH"))
    insat.add_argument("--registration-radius-km", type=float)
    insat.add_argument("--product-only", action="store_true", help="Skip the separate withheld-observation benchmark")
    verify = sub.add_parser("verify-insat", help="Verify an extracted INSAT run against its manifest")
    verify.add_argument("--run", required=True, help="Directory containing manifest.json")
    verify.add_argument("--input", help="Original observations for optional input checksum verification")
    quality = sub.add_parser("qualify-insat", help="Check native TIR1 observations against their HDF5 source values")
    quality.add_argument("--input", required=True, type=Path, help="Directory of original L1B STD HDF5 observations")
    quality.add_argument("--output", required=True, type=Path, help="JSON evidence file")
    quality.add_argument("--platform", choices=("3DS", "3DR"), default="3DS")
    quality.add_argument("--catalogue", type=Path, help="Match original product names and nominal times to catalogue JSON")
    quality.add_argument("--source-reference", help="Optional public dataset identifier or acquisition reference")
    args = parser.parse_args(argv)
    if args.cmd == "qualify-insat":
        from satflow.qualification import qualify
        try:
            files = [p for p in paths_in(args.input) if p.suffix.lower() in {".h5", ".hdf5"}]
            print(qualify(files, args.output, args.platform, args.source_reference, args.catalogue))
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.exit(1, f"Qualification failed: {error}\n")
        return 0
    if args.cmd == "verify-insat":
        from satflow.insat import verify_insat
        try:
            summary = verify_insat(args.run, args.input)
        except (ValueError, KeyError, TypeError, OSError) as error:
            parser.exit(1, f"Verification failed: {error}\n")
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd=="dashboard":
        import subprocess
        import sys
        from importlib.metadata import distribution
        app = Path(__file__).resolve().parents[2]/"dashboard"/"app.py"
        if not app.is_file():
            dist = distribution("satflow-interp")
            app = next(dist.locate_file(f) for f in dist.files
                       if f.as_posix().endswith("share/satflow/dashboard/app.py"))
        return subprocess.call([sys.executable,"-m","streamlit","run",str(app),
                                "--server.address",args.address,"--server.port",str(args.port),
                                "--browser.gatherUsageStats=false"])
    if args.cmd=="insat":
        from satflow.insat import run_insat
        print(run_insat(paths_in(args.input), args.output, parts=args.parts, method=args.method,
                        checkpoint=args.checkpoint, roi=args.roi, radius_km=args.registration_radius_km,
                        validate=not args.product_only))
        return 0
    if args.cmd=="train-motion":
        from satflow.study import train_from_manifest
        train_from_manifest(args.manifest,args.output,args.epochs)
        return 0
    if args.cmd=="evaluate-study":
        from satflow.study import evaluate_manifest
        print(json.dumps(evaluate_manifest(args.manifest,args.output,args.motion_checkpoint,args.same_day_holdout),indent=2))
        return 0
    if args.cmd=="interpolate":
        candidates = None
        if args.config:
            import yaml
            candidates = yaml.safe_load(Path(args.config).read_text())["preferred_variables"]
            if not isinstance(candidates,list) or not all(isinstance(k,str) for k in candidates):
                raise ValueError("Invalid preferred_variables in sensor config")
        a,b = [open_satellite_frame(p,args.variable,candidates) for p in (args.frame_a,args.frame_b)]
        pair_time(a,b,args.t)
        if args.method in ("motion","learned","symmetric"):
            from satflow.study import require_kelvin
            require_kelvin(a)
        model = predictor(args.method,args.checkpoint)
        out = model(a.array,b.array,args.t)
        save_interpolated_frame(args.output,out,a,b,args.method,args.t,getattr(model,"provenance",{}))
    elif args.cmd=="evaluate":
        a,b = [open_satellite_frame(p,args.variable) for p in (args.prediction,args.target)]
        check_grid(a,b)
        if a.time != b.time:
            raise ValueError("Reference time differs from prediction")
        metrics = compute_metrics(a.array,b.array,args.data_range)
        text = json.dumps(metrics,indent=2,allow_nan=False)
        print(text)
        if args.json_output:
            path = Path(args.json_output)
            if path.resolve() in (a.path,b.path):
                raise ValueError("Report would overwrite an observation")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(text,encoding="utf-8")
    elif args.cmd=="demo":
        from satflow.demo import write_demo
        write_demo(args.output)
    elif args.cmd=="fetch-goes":
        from satflow.data.fetch import fetch_goes
        fetch_goes(args.day,args.hour,args.output,args.roi)
    else:
        frames = observations(paths_in(args.input))
        if args.cmd=="sequence":
            sequence(frames,args.output,args.method,args.checkpoint,args.parts,args.minutes,args.references)
        elif args.cmd=="benchmark":
            benchmark(frames,args.output,args.checkpoint,args.minutes,args.data_range,args.same_day_holdout,
                      args.motion_checkpoint,args.spatial_holdout)
        else:
            from satflow.models.refinement import train as fit
            examples = ((a.array,g.array,b.array,t) for a,g,b,t in triplets(frames,args.minutes))
            days = {str(f.time.astype("datetime64[D]")) for f in frames}
            fit(examples,args.output,args.epochs,str(frames[0].dataset.attrs.get("platform_ID","unspecified")),days,times=[f.time for f in frames])
    return 0


if __name__=="__main__":
    raise SystemExit(main())
