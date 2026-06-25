import numpy as np

from satflow.eval.metrics import compute_metrics


def test_compute_metrics_identical_images():
    image = np.ones((16, 16), dtype=np.float32)
    metrics = compute_metrics(image, image, data_range=1.0)
    assert metrics["mse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["ssim"] == 1.0

