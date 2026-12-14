import numpy as np
import pytest

from verification import landau_reference as ref
from verification import landau_run as run
from verification.streaming_reference import solve


@pytest.mark.parametrize("me", [0.25, 0.04, 0.00027245])
def test_spectral_landau(me):
    k = ref.stiffness(8, me)
    values = np.linalg.eigvalsh(k)
    np.testing.assert_allclose(values[:4], 0, atol=1e-12)
    assert values[4] > 1e-3
    x = ref.launches(8, me)[:, :2]
    expected = ref.rates(me)
    np.testing.assert_allclose((x * (k @ x)).sum(0) / (x * x).sum(0), expected, atol=2e-12)
    # A larger basis must preserve every lower-degree bilinear form.
    idx = np.arange(len(ref.modes(4)))
    select = np.r_[idx, idx + len(k) // 2]
    np.testing.assert_allclose(k[np.ix_(select, select)], ref.stiffness(4, me), atol=2e-12)


def test_extended_reference(tmp_path):
    run.reference(tmp_path, 0.25, [8])
    base = run.wave_reference(tmp_path, 0.25, 1.0, 8)
    extended = solve(tmp_path, 0.25, 1.0, 8, 1)
    np.testing.assert_allclose(extended[:2], base[:2], atol=1e-6, rtol=0)
    np.testing.assert_allclose(extended[:, :2], extended[:, 3:5], atol=1e-11)
