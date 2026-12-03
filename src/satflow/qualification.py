"""Compare decoded INSAT L1B TIR1 observations against original HDF5 values."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from .data.nc_io import local_path, open_satellite_frame
from .insat import digest_file


def attribute(node, key, default=""):
    value = np.asarray(node.attrs.get(key, default)).item()
    return value.decode().strip() if isinstance(value, bytes) else str(value).strip()


def acquisition_time(raw):
    for fmt in ("%d-%b-%YT%H:%M:%S", "%d-%b-%YT%H:%M:%S.%f"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def packed_values(node, values):
    """Apply metadata in packed units before scaling. Work in float64."""
    raw = np.asarray(values)
    valid = np.isfinite(raw)
    for key in ("_FillValue", "FillValue", "missing_value"):
        if key in node.attrs:
            valid &= ~np.isin(raw, np.asarray(node.attrs[key]).ravel())
    out = raw.astype("float64") * float(attribute(node, "scale_factor", 1))
    out += float(attribute(node, "add_offset", 0))
    return np.where(valid, out, np.nan)


def compare(actual, expected, tolerance, label, row):
    finite = np.isfinite(expected)
    wrong = np.logical_xor(np.isfinite(actual), finite)
    errors = np.abs(actual[finite] - expected[finite])
    wrong[finite] |= errors > tolerance
    if wrong.any():
        y, x = np.argwhere(wrong)[0]
        raise ValueError(f"{label} mismatch at native row {row + y}, column {x}")
    return float(errors.max()) if errors.size else 0.


def audit_file(path, prefix):
    before = path.stat()
    frame = open_satellite_frame(path)
    with h5py.File(path, "r") as source:
        original = attribute(source, "HDF_Product_File_Name") or path.name
        match = re.fullmatch(r"(3[SR])IMG_(\d{2}[A-Z]{3}\d{4})_(\d{4})_L1B_STD(?:_V\d+R\d+)?\.H5",
                             original.upper())
        if not match or match[1] != prefix:
            raise ValueError(f"{path.name}: expected an original {prefix}IMG L1B STD product name")
        platform = "INSAT-3DS" if prefix == "3S" else "INSAT-3DR"
        declared = attribute(source, "Satellite_Name").upper().replace("-", "")
        if declared != platform.replace("-", "") or frame.is_generated:
            raise ValueError(f"{path.name}: source platform or observation identity mismatch")
        start = acquisition_time(attribute(source, "Acquisition_Start_Time"))
        nominal = datetime.strptime(match[2]+match[3], "%d%b%Y%H%M").replace(tzinfo=timezone.utc)
        if abs((start-nominal).total_seconds()) > 90:
            raise ValueError(f"{path.name}: acquisition start differs from nominal filename time by over 90 s")
        if frame.time != np.datetime64(start.replace(tzinfo=None), "us"):
            raise ValueError(f"{path.name}: decoded timestamp differs from the source acquisition start")
        counts = source["IMG_TIR1"]
        height, width = counts.shape[-2:]
        if frame.array.shape != (height, width) or np.prod(counts.shape[:-2]) != 1:
            raise ValueError(f"{path.name}: expected a single thermal-grid image")
        table = source["IMG_TIR1_TEMP"]
        if attribute(table, "units", "K").lower() not in {"k", "kelvin", "kelvins"}:
            raise ValueError(f"{path.name}: unexpected lookup-table units")
        lut = packed_values(table, table[...]).squeeze()
        geo = []
        for name in ("Latitude", "Longitude"):
            node = next((source[k] for k in (name+"_IR", name)
                         if k in source and source[k].shape[-2:] == (height, width)), None)
            if node is None:
                raise ValueError(f"{path.name}: no thermal-grid {name}")
            geo.append(node)
        maximum = dict(kelvin=0., latitude_degrees=0., longitude_degrees=0.)
        valid_count = 0
        samples = []
        for row in range(0, height, 128):
            block = slice(row, min(row+128, height))
            shape = (block.stop-row, width)
            raw = counts[..., block, :].reshape(shape)
            good = (raw >= 0) & (raw < len(lut))
            for key in ("_FillValue", "FillValue", "missing_value"):
                if key in counts.attrs:
                    good &= ~np.isin(raw, counts.attrs[key])
            lat, lon = (packed_values(n, n[..., block, :].reshape(shape)) for n in geo)
            on_earth = (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
            expected = np.full(shape, np.nan)
            good &= on_earth
            expected[good] = lut[raw[good]]
            expected[expected <= 0] = np.nan
            valid = np.isfinite(expected)
            valid_count += int(valid.sum())
            for key, actual, reference, tolerance in (
                ("kelvin", frame.array[block], expected, 1e-4),
                ("latitude_degrees", frame.dataset.latitude.values[block], np.where(on_earth, lat, np.nan), 1e-6),
                ("longitude_degrees", frame.dataset.longitude.values[block], np.where(on_earth, lon, np.nan), 1e-6),
            ):
                maximum[key] = max(maximum[key], compare(actual, reference, tolerance, key, row))
            if valid.any() and len(samples) < 3:
                y, x = np.unravel_index(int(np.flatnonzero(valid)[valid.sum()//2]), shape)
                samples.append(dict(row=int(row+y), column=int(x), count=int(raw[y,x]),
                                    kelvin=float(expected[y,x]), latitude=float(lat[y,x]), longitude=float(lon[y,x])))
        if not valid_count:
            raise ValueError(f"{path.name}: no valid thermal pixels")
    digest = digest_file(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"{path.name}: source changed during qualification")
    return dict(file=path.name, original_product=original, platform=platform, sha256=digest,
                acquisition_utc=start.isoformat(), nominal_utc=nominal.isoformat(), shape=[height,width],
                valid_pixels=valid_count, missing_pixels=height*width-valid_count,
                max_absolute_difference=maximum, source_samples=samples)


def match_catalogue(catalogue, records, prefix):
    raw = catalogue.read_bytes()
    manifest = json.loads(raw)
    if manifest["dataset_id"] != prefix + "IMG_L1B_STD":
        raise ValueError("Catalogue dataset differs from the requested platform")
    entries = manifest["entries"]
    by_name = {entry["identifier"].upper().removesuffix(".H5"): entry for entry in entries}
    if len(by_name) != len(entries) or len(entries) != len(records):
        raise ValueError("Expected one catalogue record for each source file")
    ids = set()
    for scan in records:
        key = scan["original_product"].upper().removesuffix(".H5")
        entry = by_name.get(key)
        if entry is None or acquisition_time(entry["nominal_utc"]) != acquisition_time(scan["nominal_utc"]):
            raise ValueError(f"Catalogue identity or nominal UTC mismatch for {scan['original_product']}")
        granule_id = str(entry["granule_id"])
        if not granule_id.isdigit() or granule_id in ids:
            raise ValueError("Expected distinct numeric catalogue granule IDs")
        ids.add(granule_id)
        scan["granule_id"] = granule_id
    return {"file": catalogue.name, "sha256": hashlib.sha256(raw).hexdigest(), "dataset_id": manifest["dataset_id"]}


def qualify(paths, output, platform, source_reference=None, catalogue=None):
    paths = [local_path(p) for p in paths]
    if len(set(paths)) < 3 or len(set(paths)) != len(paths):
        raise ValueError("Supply at least three distinct original HDF5 observations")
    output = local_path(output)
    if output in paths or output.suffix.lower() != ".json":
        raise ValueError("Choose a separate .json output file")
    records = [audit_file(p, {"3DS":"3S","3DR":"3R"}[platform]) for p in paths]
    records.sort(key=lambda r:r["acquisition_utc"])
    intervals = []
    for a, b in zip(records, records[1:]):
        gap = (datetime.fromisoformat(b["acquisition_utc"])-datetime.fromisoformat(a["acquisition_utc"])).total_seconds()
        nominal_gap = (datetime.fromisoformat(b["nominal_utc"])-datetime.fromisoformat(a["nominal_utc"])).total_seconds()
        if nominal_gap != 1800 or abs(gap-1800) > 30 or a["shape"] != b["shape"]:
            raise ValueError(f"Expected consecutive 30-minute scans on the same thermal dimensions: {a['file']}, {b['file']}")
        intervals.append(gap)
    report = dict(schema_version=1, source_agreement="passed", platform=records[0]["platform"],
                  source_reference=source_reference, intervals_seconds=intervals, scans=records)
    if catalogue is not None:
        catalogue = local_path(catalogue)
        if output == catalogue:
            raise ValueError("The report must be separate from its catalogue input")
        report["catalogue"] = match_catalogue(catalogue, records, {"3DS":"3S","3DR":"3R"}[platform])
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return output
