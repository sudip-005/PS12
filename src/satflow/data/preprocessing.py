from __future__ import annotations

import numpy as np


def replace_invalid(array: np.ndarray, fill_value: float | None = None) -> np.ndarray:
    cleaned = array.astype(np.float32, copy=True)
    invalid = ~np.isfinite(cleaned)
    if not invalid.any():
        return cleaned

    if fill_value is None:
        valid = cleaned[~invalid]
        fill_value = float(np.nanmedian(valid)) if valid.size else 0.0
    cleaned[invalid] = fill_value
    return cleaned


def robust_normalize(
    array: np.ndarray,
    lower_percentile: float = 1,
    upper_percentile: float = 99,
) -> tuple[np.ndarray, tuple[float, float]]:
    cleaned = replace_invalid(array)
    lo, hi = np.percentile(cleaned, [lower_percentile, upper_percentile])
    if hi <= lo:
        hi = lo + 1.0
    normalized = np.clip((cleaned - lo) / (hi - lo), 0.0, 1.0)
    return normalized.astype(np.float32), (float(lo), float(hi))


def denormalize(normalized: np.ndarray, scale: tuple[float, float]) -> np.ndarray:
    lo, hi = scale
    return (normalized.astype(np.float32) * (hi - lo) + lo).astype(np.float32)


def normalize_pair(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    lower_percentile: float = 1,
    upper_percentile: float = 99,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    stacked = np.stack([replace_invalid(frame_a), replace_invalid(frame_b)], axis=0)
    lo, hi = np.percentile(stacked, [lower_percentile, upper_percentile])
    if hi <= lo:
        hi = lo + 1.0
    a = np.clip((stacked[0] - lo) / (hi - lo), 0.0, 1.0)
    b = np.clip((stacked[1] - lo) / (hi - lo), 0.0, 1.0)
    return a.astype(np.float32), b.astype(np.float32), (float(lo), float(hi))

