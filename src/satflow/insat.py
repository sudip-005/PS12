"""Calibrate, co-register, interpolate and evaluate a dated TIR1 series."""
import hashlib
import json
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .data.nc_io import check_grid, local_path, open_satellite_frame
from .data.navigation import align_navigation, geographic_coordinates
from .study import require_kelvin
from .workflows import benchmark, sequence


@dataclass(frozen=True)
class Scan:
    source: Path
    cache: Path
    time: np.datetime64
    digest: str


def digest_file(path):
    digest = hashlib.sha256()
    with local_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Scans:
    """A slice is a view; long time series share a bounded decoded-frame cache."""
    def __init__(self, records, load):
        self.records = records
        self.load = load

    def __len__(self):
        return len(self.records)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return Scans(self.records[key], self.load)
        return self.load(self.records[key])


def _save_cache(frame, path):
    dataset = frame.dataset.assign_coords(time=frame.time)
    for name in dataset.variables:
        dataset[name].encoding = {}
    dataset.to_netcdf(path, engine="scipy")


def _prepare(paths, folder, roi):
    records = []
    for index, path in enumerate(paths):
        frame = open_satellite_frame(path, roi=roi)
        platform = re.sub(r"[^A-Z0-9]", "", str(frame.dataset.attrs.get("platform_ID","")).upper())
        if platform not in {"INSAT3DS","INSAT3DR","3S","3R","3SIMG","3RIMG"}:
            raise ValueError(f"{path.name}: expected INSAT-3DS or INSAT-3DR platform metadata")
        if frame.dataset.attrs.get("channel") != "TIR1":
            raise ValueError(f"{path.name}: expected channel TIR1")
        if frame.time is None or frame.is_generated:
            raise ValueError(f"{path.name}: expected a dated original observation")
        require_kelvin(frame)
        coords = frame.dataset.coords
        if any(k in coords for k in ("latitude", "lat", "longitude", "lon")):
            _, _, navigated = geographic_coordinates(frame)
            frame.array[~navigated] = np.nan
        else:
            mapping = frame.attrs.get("grid_mapping")
            if (mapping not in coords or not coords[mapping].attrs.get("grid_mapping_name")
                    or any(k not in coords for k in frame.dims)):
                raise ValueError(f"{path.name}: expected latitude/longitude or projected axes with a CF grid mapping")
        if not np.isfinite(frame.array).any():
            raise ValueError(f"{path.name}: no valid navigated thermal pixels")
        frame.dataset.attrs["platform_ID"] = "INSAT-3DS" if platform in {"INSAT3DS","3S","3SIMG"} else "INSAT-3DR"
        frame.dataset[frame.variable_name].attrs["units"] = "K"
        cache = folder / f"{index}.nc"
        _save_cache(frame, cache)
        records.append(Scan(path, cache, frame.time, digest_file(path)))
    records.sort(key=lambda r:r.time)
    for a,b in zip(records,records[1:]):
        if abs((b.time-a.time)/np.timedelta64(1,"m")-30) > .5:
            raise ValueError(f"Expected consecutive 30-minute observations: {a.source.name}, {b.source.name}")
    return records


def run_insat(paths, output_root, *, parts=2, method="symmetric", checkpoint=None, roi=None,
              radius_km=None, validate=True):
    paths = [Path(p).resolve() for p in paths]
    if len(paths)<2 or len(set(paths))!=len(paths):
        raise ValueError("Supply at least two distinct original INSAT files")
    if parts not in (2,4):
        raise ValueError("Choose 2 or 4 subdivisions")
    if radius_km is not None and (not np.isfinite(radius_km) or not 0 < radius_km <= np.pi*6371):
        raise ValueError("Registration radius must be a positive distance on Earth")
    root = Path(output_root)
    root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".building-") as tmp:
        work = Path(tmp)
        records = _prepare(paths, work, roi)
        reference = open_satellite_frame(records[0].cache)
        changes = []
        for record in records[1:]:
            frame = open_satellite_frame(record.cache)
            try:
                check_grid(reference,frame)
            except ValueError:
                if radius_km is None:
                    raise
                aligned = align_navigation(frame,reference,radius_km)
                _save_cache(aligned,record.cache)
                changes.append(record.source.name)

        @lru_cache(maxsize=3)
        def load(record):
            return replace(open_satellite_frame(record.cache),path=record.source)

        frames = Scans(records,load)
        product = work/"product"
        series = product/"sequence"
        sequence(frames,series,method,checkpoint,parts,30)
        report_link = ""
        withheld_count = (len(frames)-1)//2 if validate else 0
        if withheld_count:
            # A, withheld B, C at 30-minute intervals provide 60→30 validation.
            assessment = product/"withheld"
            benchmark(frames,assessment,checkpoint if method in ("learned","symmetric") else None,30,160,
                      motion_checkpoint=checkpoint if method=="motion" else None)
            report_link = '<p><a href="withheld/report.html">60-minute inputs: validation at observed 30-minute times</a></p>'
        generated = []
        for path in sorted(series.glob("*.nc")):
            frame = open_satellite_frame(path)
            check_grid(reference, frame)
            if frame.time is None or not np.isfinite(frame.array).any():
                raise ValueError(f"No valid timestamped reconstruction in {path.name}")
            generated.append(dict(file="sequence/"+path.name,time_utc=str(frame.time),
                                  valid_fraction=float(np.isfinite(frame.array).mean()),sha256=digest_file(path)))
        expected = [a.time+(b.time-a.time)*(j/parts)
                    for a,b in zip(records,records[1:]) for j in range(1,parts)]
        if [np.datetime64(g["time_utc"]) for g in generated] != expected:
            raise ValueError("Exported timestamps differ from the requested subdivisions")
        manifest = dict(platform=str(reference.dataset.attrs["platform_ID"]),channel="TIR1",units="K",
                        nominal_output_minutes=30/parts,method=method,
                        checkpoint_sha256=frame.dataset.attrs.get("checkpoint_sha256"),
                        roi=roi,registration_radius_km=radius_km,registered_files=changes,
                        inputs=[dict(file=r.source.name,time_utc=str(r.time),sha256=r.digest) for r in records],
                        generated=generated,withheld_reference_count=withheld_count)
        (product/"index.html").write_text(
            '<meta charset="utf-8"><title>INSAT thermal interpolation</title><h1>INSAT TIR1 reconstruction</h1>'
            f'<p>{escape(manifest["platform"])} · {30/parts:g}-minute nominal cadence · '
            f'{len(generated)} generated frames from {len(records)} observations.</p>'
            '<img src="sequence/comparison.gif" alt="Observed and interpolated thermal sequence">'
            '<p><a href="manifest.json">UTC times, input identities and output checksums</a></p>'+report_link,
            encoding="utf-8")
        manifest["schema_version"] = 1
        manifest["supporting_files"] = {
            path.relative_to(product).as_posix(): digest_file(path)
            for path in sorted(product.rglob("*")) if path.is_file() and path.suffix != ".nc"
        }
        (product/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        load.cache_clear()
        start = np.datetime_as_string(records[0].time, unit="m").replace(":","")
        destination = root / f"insat-{start}-{uuid4().hex[:8]}"
        product.rename(destination)
    return destination


def verify_insat(run_dir, input_dir=None):
    """Check the extracted run against its manifest and, optionally, the original files."""
    root = Path(run_dir).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version", 1) != 1:
        raise ValueError("Unsupported INSAT manifest version")
    inputs, products = manifest["inputs"], manifest["generated"]
    interval = manifest["nominal_output_minutes"]
    if interval not in (7.5, 15) or len(inputs) < 2:
        raise ValueError("Invalid INSAT cadence or input count")
    times = [np.datetime64(row["time_utc"], "ns") for row in inputs]
    gaps = np.diff(times) / np.timedelta64(1, "m")
    if not np.isfinite(gaps).all() or np.any(np.abs(gaps - 30) > .5):
        raise ValueError("Manifest inputs are outside the 30-minute cadence")
    parts = int(30 / interval)
    expected = [a + (b-a)*(j/parts) for a,b in zip(times, times[1:]) for j in range(1, parts)]
    if expected != [np.datetime64(p["time_utc"], "ns") for p in products]:
        raise ValueError("Manifest generated times differ from the input subdivisions")
    actual = {p.relative_to(root).as_posix(): p for p in (root / "sequence").glob("*.nc")}
    if sorted(actual) != sorted(row["file"] for row in products):
        raise ValueError("Generated NetCDF inventory differs from the manifest")

    def check_file(path, digest):
        path = local_path(path)
        if not path.is_file() or digest_file(path) != digest:
            raise ValueError(f"Missing file or SHA-256 mismatch: {path.name}")

    for row in products:
        path = actual[row["file"]]
        check_file(path, row["sha256"])
        frame = open_satellite_frame(path)
        meta = frame.dataset.attrs
        if (frame.time != np.datetime64(row["time_utc"]) or not frame.is_generated
                or meta.get("satflow_method") != manifest["method"]
                or meta.get("checkpoint_sha256") != manifest["checkpoint_sha256"]
                or meta.get("platform_ID") != manifest["platform"] or meta.get("channel") != "TIR1"
                or frame.attrs.get("units") != "K"):
            raise ValueError(f"Export metadata differs from the manifest: {path.name}")
    supporting = manifest.get("supporting_files", {})
    if "schema_version" in manifest and not {"index.html", "sequence/comparison.gif"} <= supporting.keys():
        raise ValueError("Manifest is missing required report files")
    for name, digest in supporting.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Report file is outside the run directory")
        check_file(path, digest)
    if input_dir is not None:
        sources = {p.name: p for p in Path(input_dir).iterdir() if p.is_file()}
        for row in inputs:
            if row["file"] not in sources:
                raise ValueError(f"Missing source observation: {row['file']}")
            check_file(sources[row["file"]], row["sha256"])
    return {"verified_frames": len(products), "verified_supporting_files": len(supporting),
            "verified_source_files": len(inputs) if input_dir is not None else 0}
