import numpy as np

from satflow.data.preprocessing import denormalize, normalize_pair


def test_normalize_pair_roundtrip_midpoint_scale():
    a = np.array([[0, 1], [2, 3]], dtype=np.float32)
    b = np.array([[1, 2], [3, 4]], dtype=np.float32)
    norm_a, norm_b, scale = normalize_pair(a, b, lower_percentile=0, upper_percentile=100)
    restored = denormalize(norm_a, scale)
    np.testing.assert_allclose(restored, a)
    assert norm_a.shape == norm_b.shape

