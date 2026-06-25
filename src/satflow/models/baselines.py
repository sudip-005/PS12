from __future__ import annotations

import cv2
import numpy as np


def linear_interpolate(frame_a: np.ndarray, frame_b: np.ndarray, t: float = 0.5) -> np.ndarray:
    return ((1.0 - t) * frame_a + t * frame_b).astype(np.float32)


def optical_flow_interpolate(frame_a: np.ndarray, frame_b: np.ndarray, t: float = 0.5) -> np.ndarray:
    """Mid-frame interpolation using dense Farneback optical flow and bidirectional warping."""
    a = _as_float_image(frame_a)
    b = _as_float_image(frame_b)

    flow_ab = cv2.calcOpticalFlowFarneback(
        a, b, None, pyr_scale=0.5, levels=4, winsize=25, iterations=5, poly_n=7, poly_sigma=1.5, flags=0
    )
    flow_ba = cv2.calcOpticalFlowFarneback(
        b, a, None, pyr_scale=0.5, levels=4, winsize=25, iterations=5, poly_n=7, poly_sigma=1.5, flags=0
    )

    warped_a = warp_with_flow(a, flow_ab * t)
    warped_b = warp_with_flow(b, flow_ba * (1.0 - t))
    return linear_interpolate(warped_a, warped_b, t=0.5)


def warp_with_flow(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    height, width = image.shape
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _as_float_image(array: np.ndarray) -> np.ndarray:
    image = array.astype(np.float32)
    image = np.nan_to_num(image, nan=float(np.nanmedian(image)))
    return np.clip(image, 0.0, 1.0)

