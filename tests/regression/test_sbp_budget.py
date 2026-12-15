import numpy as np
import pytest

from workflows.sbp import minimum as m
from workflows.sbp import transport

pytestmark = pytest.mark.verification


@pytest.mark.slow
def test_rk4_neutral_crossing():
    kinetic = m.characteristics(128, 32, 2.4)
    rows = m.check_rk4(m.marginal(12, kinetic), kinetic)
    assert len(rows) == 6
    for row in rows:
        assert row["predicted"] == pytest.approx(row["measured"], abs=1e-8)


@pytest.mark.slow
def test_turbulence_budget_on_actual_stage():
    import jax.numpy as jnp

    # Use one short RK4 step to compare the directional derivative of W_H
    # against the independent sum of linear, nonlinear and upwind contributions.
    dt = 1e-6
    f, advance, _, _ = transport.experiment(12, 5, 3, 8, 4, 6.9, dt, 1)
    eps = jnp.array(0.3)
    f, before = advance(f, eps)
    _, after = advance(f, eps)

    def rate(d):
        return d["linear_high"] + d["nonlinear_high"] - eps * d["sink_high"]

    np.testing.assert_allclose(
        (after["high"] - before["high"]) / dt, (rate(before) + rate(after)) / 2, rtol=1e-7
    )
    assert before["sink"] > 0
    np.testing.assert_allclose(before["spectrum"].sum(), before["nonzonal"], rtol=1e-12)
