import cv2
import numpy as np


def endpoints(a, b, t):
    a, b = (np.asarray(x, dtype=np.float32) for x in (a, b))
    if a.ndim != 2 or a.shape != b.shape or not a.size:
        raise ValueError("Expected two nonempty 2D frames on the same grid")
    if not 0 <= t <= 1:
        raise ValueError("Interpolation fraction must be in [0, 1]")
    return a, b


def linear_interpolate(frame_a, frame_b, t=0.5):
    a, b = endpoints(frame_a, frame_b, t)
    if t == 0 or t == 1:
        return (a if t == 0 else b).copy()
    return (1 - t) * a + t * b


def flow_sources(a, b, t):
    """Invert each scaled forward field at the intermediate grid by fixed-point iteration."""
    if max(a.shape) > 1024:
        outputs = [np.empty_like(a), np.empty_like(b)]
        for y in range(0, a.shape[0], 768):
            for x in range(0, a.shape[1], 768):
                y0, x0 = max(0, y-96), max(0, x-96)
                tile = np.s_[y0:y+864, x0:x+864]
                values = flow_sources(a[tile], b[tile], t)
                for dest, value in zip(outputs, values):
                    core = dest[y:y+768, x:x+768]
                    core[:] = value[y-y0:y-y0+core.shape[0], x-x0:x-x0+core.shape[1]]
        return tuple(outputs)
    valid_a, valid_b = np.isfinite(a), np.isfinite(b)
    if not valid_a.any() or not valid_b.any():
        empty = np.full_like(a, np.nan)
        return empty, empty.copy()
    lo, hi = np.percentile(np.concatenate((a[valid_a], b[valid_b])), [1, 99])
    if hi <= lo:
        lo, hi = min(a[valid_a].min(), b[valid_b].min()), max(a[valid_a].max(), b[valid_b].max())
    images = []
    for raw, mask in [(a, valid_a), (b, valid_b)]:
        filled = np.where(mask, raw, np.median(raw[mask]))
        images.append(np.clip((filled - lo) * (255 / max(hi-lo, 1e-6)), 0, 255).astype('float32'))
    y, x = np.indices(a.shape, dtype=np.float32)
    warped = []
    for i, (raw, mask, step) in enumerate([(a, valid_a, t), (b, valid_b, 1-t)]):
        flow = cv2.calcOpticalFlowFarneback(images[i], images[1-i], None, .5, 4, 25, 5, 7, 1.5, 0)
        mx, my = x, y
        for _ in range(4):
            displacement = cv2.remap(flow, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mx, my = x - np.float32(step) * displacement[..., 0], y - np.float32(step) * displacement[..., 1]
        value = cv2.remap(np.where(mask, raw, 0), mx, my, cv2.INTER_LINEAR)
        support = cv2.remap(mask.astype('float32'), mx, my, cv2.INTER_LINEAR)
        value[support < 1] = np.nan
        warped.append(value)
    return tuple(warped)


def optical_flow_interpolate(frame_a, frame_b, t=0.5):
    a, b = endpoints(frame_a, frame_b, t)
    if t in (0, 1):
        return linear_interpolate(a, b, t)
    left, right = flow_sources(a, b, t)
    mid = np.where(np.isfinite(left) & np.isfinite(right), (1-t)*left + t*right,
                   np.where(np.isfinite(left), left, right))
    return np.where(np.isfinite(a) & np.isfinite(b), mid, np.nan)
