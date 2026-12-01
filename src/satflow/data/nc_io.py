from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import xarray as xr


@dataclass
class SatelliteFrame:
    array: np.ndarray
    variable_name: str
    dataset: xr.Dataset
    attrs: dict
    path: Path
    time: np.datetime64 | None

    @property
    def dims(self):
        return self.dataset[self.variable_name].dims


def timestamp(value):
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        value = dt
    result = np.datetime64(value, "ns")
    if np.isnat(result):
        raise ValueError("Invalid acquisition time")
    return result


def insat_dataset(path):
    with h5py.File(path, "r") as h:
        image = h["IMG_TIR1"]
        counts = np.asarray(image).squeeze()
        lut_node = h["IMG_TIR1_TEMP"]
        lut = np.asarray(lut_node).squeeze()
        if counts.ndim != 2 or lut.ndim != 1 or counts.dtype.kind not in "iu":
            raise ValueError("Expected one TIR1 count image and a 1D temperature lookup table")
        valid = (counts >= 0) & (counts < len(lut))
        for k in ("_FillValue", "FillValue", "missing_value"):
            if k in image.attrs:
                valid &= counts != np.asarray(image.attrs[k]).item()
        temp = np.where(valid, lut[np.clip(counts.astype(np.int64), 0, len(lut)-1)], np.nan).astype('float32')
        for k in ("_FillValue", "FillValue", "missing_value"):
            if k in lut_node.attrs:
                temp[temp == np.asarray(lut_node.attrs[k]).item()] = np.nan
        temp[temp <= 0] = np.nan
        ds = xr.Dataset({"brightness_temperature": (("y","x"), temp, {"units":"K"})})
        for key in ("Latitude", "Longitude", "Latitude_IR", "Longitude_IR"):
            if key not in h or h[key].shape[-2:] != counts.shape:
                continue
            node = h[key]
            raw = np.asarray(node).squeeze()
            geo = raw.astype('float64')
            for k in ("_FillValue", "FillValue", "missing_value"):
                if k in node.attrs:
                    geo[raw == np.asarray(node.attrs[k]).item()] = np.nan
            coord = "latitude" if key.startswith("Lat") else "longitude"
            ds.coords[coord] = (("y","x"), geo * float(np.asarray(node.attrs.get("scale_factor",1)).item())
                                + float(np.asarray(node.attrs.get("add_offset",0)).item()))
        def attr(k):
            val = np.asarray(h.attrs.get(k, "")).item()
            return val.decode().strip() if isinstance(val, bytes) else str(val).strip()
        date, hour = attr("Acquisition_Date"), attr("Acquisition_Time")
        for pattern in ("%d%b%Y %H%M", "%d%m%Y %H%M", "%d-%b-%Y %H:%M:%S", "%d%b%Y %H:%M"):
            try:
                dt = datetime.strptime(f"{date} {hour}", pattern)
            except ValueError:
                continue
            ds.attrs["time_coverage_start"] = dt.isoformat()
            break
        else:
            import re
            m = re.search(r"_(\d{2}[A-Za-z]{3}\d{4})_(\d{4})_",path.name)
            if m:
                ds.attrs["time_coverage_start"] = datetime.strptime("".join(m.groups()), "%d%b%Y%H%M").isoformat()
        if not {"latitude","longitude"} <= set(ds.coords):
            raise ValueError("Native INSAT product requires matching thermal-grid latitude and longitude")
        ds.attrs.update(platform_ID=attr("Satellite_Name") or path.name.split("IMG_")[0], channel="TIR1")
        return ds


def open_satellite_frame(path, variable=None, candidates=None):
    path = Path(path).resolve()
    ds = None
    if path.suffix.lower() in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as h:
            native = "IMG_TIR1" in h and "IMG_TIR1_TEMP" in h
        if native:
            ds = insat_dataset(path)
            if variable == "IMG_TIR1":
                variable = "brightness_temperature"
    if ds is None:
        for engine in (None, "scipy", "h5netcdf"):
            try:
                ds = xr.open_dataset(path, engine=engine)
                break
            except (OSError, ValueError, ImportError) as exc:
                last = exc
        else:
            raise OSError(f"Cannot open {path.name}: {last}") from last
    with ds:
        return read_dataset(ds, path, variable, candidates)


def read_dataset(ds, path, variable=None, candidates=None):
    names = candidates or ("brightness_temperature","CMI","Rad","IMG_TIR1","TIR1","data")
    name = variable or next((k for k in names if k in ds.data_vars), None)
    if name not in ds.data_vars:
        raise ValueError("Select an existing image variable explicitly")
    image = ds[name].squeeze(drop=True)
    if image.ndim != 2:
        raise ValueError("Select a file containing one 2D observation")
    attrs = dict(image.attrs)
    arr = np.array(image.values, dtype="float32", copy=True)
    if name in ("Rad","CMI") and "band_id" in ds and int(ds.band_id.values.item()) != 13:
        raise ValueError("Expected GOES ABI channel 13")
    if name == "Rad":
        fk1, fk2, bc1, bc2 = (float(ds[k].values.item()) for k in
                               ("planck_fk1","planck_fk2","planck_bc1","planck_bc2"))
        with np.errstate(divide="ignore", invalid="ignore"):
            arr = np.where(arr>0, (fk2/np.log1p(fk1/arr)-bc1)/bc2, np.nan)
        if bc2 == 0:
            raise ValueError("Invalid Planck calibration")
        attrs = {"units":"K", "long_name":"brightness temperature",
                 **{k:v for k,v in attrs.items() if k=="grid_mapping"}}
        name = "brightness_temperature"
    if name in ("IMG_TIR1","TIR1") and attrs.get("units") not in ("K","kelvin","Kelvin"):
        raise ValueError("TIR1 requires calibrated Kelvin values or IMG_TIR1_TEMP lookup table")
    if "DQF" in ds:
        quality = ds["DQF"].squeeze(drop=True)
        if quality.dims != image.dims or quality.shape != arr.shape:
            raise ValueError("Quality mask grid mismatch")
        arr[quality.values != 0] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    grid = xr.Dataset({name: (image.dims, arr, attrs)})
    geom = set(image.dims) | {"latitude","longitude","lat","lon",attrs.get("grid_mapping")}
    for key in geom:
        if key and key in ds and set(ds[key].dims).issubset(image.dims):
            grid.coords[key] = ds[key].load().reset_coords(drop=True)
    if attrs.get("grid_mapping") and attrs["grid_mapping"] not in grid:
        raise ValueError("Referenced grid mapping is missing")
    for k in ("platform_ID","instrument_ID","scene_id","channel","satflow_method","training_domain","checkpoint_sha256"):
        if k in ds.attrs:
            grid.attrs[k] = ds.attrs[k]
    if "band_id" in ds:
        grid.attrs["channel"] = str(ds["band_id"].values.item())
    value = ds.attrs.get("time_coverage_start")
    for k in ("time","t"):
        if k in ds and ds[k].size == 1 and ds[k].dtype.kind=="M":
            value = ds[k].values.reshape(-1)[0]
            break
    when = timestamp(value) if value is not None else None
    return SatelliteFrame(arr, name, grid, attrs, path, when)


def check_grid(a,b):
    if (a.variable_name, a.dims, a.array.shape, a.attrs.get("units")) != (
        b.variable_name, b.dims, b.array.shape, b.attrs.get("units")):
        raise ValueError("Image variable, dimensions, shape or units differ")
    if set(a.dataset.coords) != set(b.dataset.coords) or any(
            not a.dataset.coords[k].variable.identical(b.dataset.coords[k].variable) for k in a.dataset.coords):
        raise ValueError("Navigation grids differ")
    for k in ("platform_ID","channel","instrument_ID","scene_id"):
        if a.dataset.attrs.get(k) != b.dataset.attrs.get(k):
            raise ValueError(f"Observations differ in {k}")


def pair_time(a,b,t):
    check_grid(a,b)
    if not 0 <= t <= 1:
        raise ValueError("Fraction outside [0,1]")
    if a.time is None and b.time is None:
        return None
    if a.time is None or b.time is None or a.time >= b.time:
        raise ValueError("Expected ordered, dated observations")
    return a.time + (b.time-a.time)*t


def save_interpolated_frame(output_path, array, template, other, method, midpoint_fraction, provenance=None):
    when = pair_time(template, other, midpoint_fraction)
    output = Path(output_path).resolve()
    if output in (template.path, other.path):
        raise ValueError("Output would overwrite an observation")
    ds = template.dataset.copy(deep=False)
    attrs = {k:v for k,v in template.attrs.items() if k in ("units","standard_name","long_name","grid_mapping")}
    ds[template.variable_name] = (template.dims, array.astype("float32"), attrs)
    ds.attrs.update(satflow_method=method, satflow_interpolated="true", midpoint_fraction=float(midpoint_fraction),
                    satflow_version="0.2.0", source_a=template.path.name, source_b=other.path.name, **(provenance or {}))
    if when is not None:
        ds = ds.assign_coords(time=when)
        ds.attrs["time_coverage_start"] = np.datetime_as_string(when, unit="ms")+"Z"
        ds.attrs.update(source_time_a=str(template.time),source_time_b=str(other.time))
    output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".nc", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        try:
            ds.to_netcdf(tmp)
        except OSError:
            ds.to_netcdf(tmp,engine="scipy")
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
