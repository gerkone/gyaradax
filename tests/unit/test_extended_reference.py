import numpy as np

from workflows.collisions import landau_run as run
from workflows.collisions.streaming_reference import solve


def test_extended_reference(tmp_path):
    run.reference(tmp_path, 0.25, [8])
    base = run.wave_reference(tmp_path, 0.25, 1.0, 8)
    extended = solve(tmp_path, 0.25, 1.0, 8, 1)
    np.testing.assert_allclose(extended[:2], base[:2], atol=1e-6, rtol=0)
    np.testing.assert_allclose(extended[:, :2], extended[:, 3:5], atol=1e-11)
