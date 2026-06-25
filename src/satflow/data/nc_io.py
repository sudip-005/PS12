from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


DEFAULT_VARIABLE_CANDIDATES = (
    "Rad",
    "CMI",
    "brightness_temperature",
    "IMG_TIR1",
    "TIR1",
    "data",
)


@dataclass(frozen=True)
class SatelliteFrame:
    array: np.ndarray
    variable_name: str
    dataset: xr.Dataset
    attrs: dict[str, Any]


def open_satellite_frame(
    path: str | Path,
    variable: str | None = None,
    candidates: tuple[str, ...] = DEFAULT_VARIABLE_CANDIDATES,
) -> SatelliteFrame:
    """Open a satellite NetCDF/HDF-style file and return a 2D data array."""
    file_path = Path(path).resolve()
    dataset = open_dataset_with_fallback(file_path)
    variable_name = variable or infer_data_variable(dataset, candidates)
    data_array = dataset[variable_name]
    array = squeeze_to_2d(data_array.values).astype(np.float32)
    return SatelliteFrame(
        array=array,
        variable_name=variable_name,
        dataset=dataset,
        attrs=dict(data_array.attrs),
    )


def infer_data_variable(dataset: xr.Dataset, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in dataset.data_vars:
            return name

    ranked = sorted(
        dataset.data_vars,
        key=lambda name: np.prod(dataset[name].shape) if dataset[name].shape else 0,
        reverse=True,
    )
    if not ranked:
        raise ValueError("No data variables found in dataset.")
    return ranked[0]


def open_dataset_with_fallback(path: Path) -> xr.Dataset:
    errors: list[str] = []
    for engine in (None, "scipy", "h5netcdf"):
        try:
            if engine is None:
                return xr.open_dataset(path)
            return xr.open_dataset(path, engine=engine)
        except Exception as exc:
            errors.append(f"{engine or 'default'}: {type(exc).__name__}: {exc}")
    joined = "\n".join(errors)
    raise OSError(f"Unable to open dataset {path} with available xarray backends:\n{joined}")


def squeeze_to_2d(values: np.ndarray) -> np.ndarray:
    squeezed = np.squeeze(values)
    if squeezed.ndim == 2:
        return squeezed
    if squeezed.ndim == 3:
        return squeezed[0]
    raise ValueError(f"Expected a 2D image-like array, got shape {values.shape}.")


def save_interpolated_frame(
    output_path: str | Path,
    array: np.ndarray,
    template: SatelliteFrame,
    variable_name: str | None = None,
    method: str = "unknown",
    midpoint_fraction: float = 0.5,
) -> None:
    """Save an interpolated 2D frame as NetCDF, preserving useful template metadata."""
    name = variable_name or template.variable_name
    source = template.dataset[template.variable_name]
    dims = source.dims[-2:] if len(source.dims) >= 2 else ("y", "x")

    output = xr.Dataset(
        data_vars={
            name: (
                dims,
                array.astype(np.float32),
                {
                    **template.attrs,
                    "interpolation_method": method,
                    "midpoint_fraction": midpoint_fraction,
                    "generated_by": "SatFlow-Interp",
                },
            )
        },
        attrs={
            **template.dataset.attrs,
            "satflow_interpolated": "true",
            "satflow_method": method,
        },
    )

    for dim in dims:
        if dim in template.dataset.coords and template.dataset.coords[dim].ndim == 1:
            output = output.assign_coords({dim: template.dataset.coords[dim]})

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.to_netcdf(output_file)
    except PermissionError:
        output.to_netcdf(output_file, engine="scipy")
