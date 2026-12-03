import numpy as np
import cv2
from skimage.metrics import structural_similarity


def compute_metrics(prediction, target, data_range=None):
    """Pointwise scores use joint valid support. Local scores require complete neighborhoods."""
    pred, truth = (np.asarray(x, dtype=np.float64) for x in (prediction, target))
    if pred.shape != truth.shape or pred.ndim != 2:
        raise ValueError("Metrics require matching 2D frames")
    valid = np.isfinite(pred) & np.isfinite(truth)
    if not valid.any():
        raise ValueError("No jointly valid pixels")
    p, q = pred[valid], truth[valid]
    if data_range is None:
        data_range = max(float(np.ptp(q)), 1.)
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("Expected a positive finite data range")
    mse = float(np.mean((p-q)**2))
    pred, truth = np.where(valid, pred, 0), np.where(valid, truth, 0)

    def interior(size):
        return cv2.erode(valid.astype('uint8'), np.ones((size, size), 'uint8'),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)

    window = min(7, *pred.shape)
    window -= 1 - window % 2
    ssim = None
    if window >= 3 and (support := interior(window)).any():
        _, scores = structural_similarity(truth, pred, win_size=window, data_range=data_range, full=True)
        ssim = float(scores[support].mean())
    support = interior(3)
    gradient_error = None
    if support.any():
        def magnitude(image):
            return np.hypot(cv2.Sobel(image, -1, 1, 0), cv2.Sobel(image, -1, 0, 1))
        gradient_error = float(np.abs(magnitude(pred)-magnitude(truth))[support].mean())
    return dict(mse=mse, mae=float(np.abs(p-q).mean()),
                psnr=float(10*np.log10(data_range**2/mse)) if mse else None,
                ssim=ssim, correlation=float(np.corrcoef(p,q)[0,1]) if p.std() and q.std() else None,
                gradient_magnitude_error=gradient_error, valid_pixels=int(valid.sum()),
                p95_absolute_error=float(np.percentile(np.abs(p-q),95)),
                target_coverage=float(valid.sum()/np.isfinite(target).sum()), data_range=float(data_range))
