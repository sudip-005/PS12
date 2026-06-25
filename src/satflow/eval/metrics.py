from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def compute_metrics(prediction: np.ndarray, target: np.ndarray, data_range: float | None = None) -> dict[str, float]:
    pred = np.nan_to_num(prediction.astype(np.float32))
    truth = np.nan_to_num(target.astype(np.float32))

    if pred.shape != truth.shape:
        raise ValueError(f"Prediction and target shapes differ: {pred.shape} != {truth.shape}")

    diff = pred - truth
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))

    if data_range is None:
        data_range = float(np.max(truth) - np.min(truth))
        if data_range <= 0:
            data_range = 1.0

    psnr = float("inf") if mse == 0 else float(20 * math.log10(data_range) - 10 * math.log10(mse))
    ssim = float(structural_similarity(truth, pred, data_range=data_range))
    corr = _correlation(pred, truth)
    grad_error = gradient_magnitude_error(pred, truth)

    return {
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
        "correlation": corr,
        "gradient_magnitude_error": grad_error,
    }


def gradient_magnitude_error(prediction: np.ndarray, target: np.ndarray) -> float:
    pred_grad = _gradient_magnitude(prediction)
    target_grad = _gradient_magnitude(target)
    return float(np.mean(np.abs(pred_grad - target_grad)))


def _gradient_magnitude(array: np.ndarray) -> np.ndarray:
    image = array.astype(np.float32)
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _correlation(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = prediction.reshape(-1)
    truth = target.reshape(-1)
    if np.std(pred) == 0 or np.std(truth) == 0:
        return 0.0
    return float(np.corrcoef(pred, truth)[0, 1])

