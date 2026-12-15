import jax.numpy as jnp
from numpy.testing import assert_allclose

from gyaradax.core.params import GKParams
from gyaradax.solver.rk4 import advance_state, default_state


def test_growth_uses_elapsed_window_time():
    p = GKParams(naverage=3, non_linear=True, adaptive_dt=True)
    state = default_state(2)
    rates = jnp.array([0.6, -1.2])
    for step, dt in enumerate((0.05, 0.02, 0.021, 0.01, 0.009), 1):
        amp = jnp.exp(rates * (state.time + dt))
        state = advance_state(state, p, step % 3 == 0, amp, jnp.ones(2), dt_used=dt)
        assert_allclose(state.last_growth_rate, rates, atol=3e-14, rtol=0)
