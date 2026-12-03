"""Register thermal observations to a common latitude/longitude grid."""
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree


def geographic_coordinates(frame):
    coords = frame.dataset.coords
    lat_name = next((k for k in ("latitude", "lat") if k in coords), None)
    lon_name = next((k for k in ("longitude", "lon") if k in coords), None)
    if not lat_name or not lon_name:
        raise ValueError("Registration needs latitude and longitude on both observations")
    lat = coords[lat_name].broadcast_like(frame.dataset[frame.variable_name]).transpose(*frame.dims).values
    lon = coords[lon_name].broadcast_like(frame.dataset[frame.variable_name]).transpose(*frame.dims).values
    valid = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 360)
    return lat, lon, valid


def _sphere(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat*np.cos(lon), cos_lat*np.sin(lon), np.sin(lat)))


def align_navigation(frame, reference, radius_km):
    """Nearest navigated source pixel on a sphere; a missing nearest pixel stays missing."""
    if not np.isfinite(radius_km) or not 0 < radius_km <= np.pi * 6371:
        raise ValueError("Registration radius must be a positive distance on Earth")
    if frame.variable_name != reference.variable_name or frame.attrs.get("units") != reference.attrs.get("units"):
        raise ValueError("Cannot register different thermal variables or units")
    for key in ("platform_ID", "channel", "instrument_ID", "scene_id"):
        if frame.dataset.attrs.get(key) != reference.dataset.attrs.get(key):
            raise ValueError(f"Cannot register observations with different {key}")
    lat, lon, valid = geographic_coordinates(frame)
    if not valid.any():
        raise ValueError("Source observation has no valid navigation")
    source = np.flatnonzero(valid)
    tree = cKDTree(_sphere(lat[valid], lon[valid]))
    rlat, rlon, dest_valid = geographic_coordinates(reference)
    dest = np.flatnonzero(dest_valid)
    result = np.full(reference.array.shape, np.nan, dtype=np.float32)
    limit = 2 * np.sin(radius_km / (2 * 6371.0))
    for start in range(0, len(dest), 131072):
        indices = dest[start:start+131072]
        points = _sphere(rlat.flat[indices], rlon.flat[indices])
        distance, nearest = tree.query(points, distance_upper_bound=limit)
        found = np.isfinite(distance)
        result.flat[indices[found]] = frame.array.flat[source[nearest[found]]]
    if not np.isfinite(result).any():
        raise ValueError("No valid thermal pixels within the registration radius")
    dataset = reference.dataset.copy(deep=False)
    dataset.attrs = dict(frame.dataset.attrs, registration="nearest_spherical",
                         registration_radius_km=float(radius_km))
    dataset[frame.variable_name] = (reference.dims, result, dict(reference.attrs))
    return replace(frame, array=result, dataset=dataset, attrs=dict(reference.attrs))
