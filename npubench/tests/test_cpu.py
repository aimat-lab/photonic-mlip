import numpy as np

from npubench.backends import get_backend
from npubench.dtypes import bf
from npubench.metrics import fourier_fit, repeat_stats


def test_bf16_backend_matches_reference_to_rounding():
    rng = np.random.default_rng(0)
    x, w = bf(rng.uniform(-1, 1, (8, 64))), bf(rng.uniform(-1, 1, (32, 64)))
    ref, b16 = get_backend("reference"), get_backend("bf16")
    y_ref, y = ref.linear(x, w), b16.linear(x, w)
    assert y.shape == (8, 32)
    assert np.max(np.abs(y - y_ref) / (np.abs(y_ref) + 1e-3)) < 2**-7


def test_repeat_stats_separates_noise_and_offset():
    rng = np.random.default_rng(1)
    y_ref = rng.normal(size=(50, 40))
    ys = y_ref + 0.1 + 0.05 * rng.normal(size=(200, 50, 40))
    st = repeat_stats(ys, y_ref)
    assert abs(st["sys"] - 0.1) < 0.005 and abs(st["noise"] - 0.05) < 0.002


def test_fourier_fit_recovers_harmonics():
    u = np.linspace(-np.pi, np.pi, 1000, endpoint=False)
    a, b = fourier_fit(u, 0.9 * np.cos(u) + 0.02 * np.cos(3 * u) - 0.01 * np.sin(2 * u), 5)
    assert np.allclose([a[1], a[3], b[2]], [0.9, 0.02, -0.01], atol=1e-10)
