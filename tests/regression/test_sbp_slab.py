"""Analytic discrete-velocity checks, independent of archived simulations."""

import numpy as np
import pytest

from verification.sbp_slab import check, recurrence

pytestmark = pytest.mark.verification


def test_electromagnetic_characteristics():
    rows = check(18)
    # Equal cell-crossing times give the same scalar solution on all four branches.
    for key in ("loss", "remaining"):
        np.testing.assert_allclose([r[key] for r in rows], rows[0][key], atol=2e-12, rtol=0)
    expected = 2 * 0.1 * 18 * np.sin(np.pi / 18) ** 6
    np.testing.assert_allclose([r["initial_loss"] for r in rows], expected, atol=1e-13, rtol=0)
    assert 0 < rows[0]["loss"] < 1 - rows[0]["remaining"] < 1


@pytest.mark.slow
def test_nonlinear_recurrence():
    # The complex sideband profile checks propagation and bracket sign as well as work.
    base, upwind = recurrence(36, strengths=(0.0, 0.1))
    for row in (base, upwind):
        assert row["half_error"] < 0.005
        assert row["half_carrier"] < 1e-6
        assert row["error"] < 0.004
        assert row["returned"] > 0.9999
    assert abs(base["loss"]) < 1e-8
    np.testing.assert_allclose(upwind["loss"], upwind["leading_loss"], rtol=0.05)
