"""Modal stability limits on prescribed matrices."""

import jax
import numpy as np


def test_filtered_probe_on_dense_nonnormal_and_slow_operators():
    import jax.numpy as jnp
    from scipy.optimize import brentq

    from gyaradax.solver.filtered_probe import block_stability_limit

    def crossing(value):
        def boundary(radius):
            z = radius * value / abs(value)
            return abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24) - 1

        return brentq(boundary, 2.5, 3.1) / abs(value)

    # Non-normal upper-triangular mixture with stationary, damped, oscillatory, and growing modes.
    modes = jnp.array([0.0, -70.0, 90j, -40.0 - 85j, 1.0 + 3j], dtype=jnp.complex128)
    upper = jnp.diag(modes) + jnp.diag(
        jnp.array([0.0, 15.0, 20.0, 10.0], dtype=jnp.complex128), k=1
    )
    q, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(42), (5, 5), dtype=jnp.complex128))
    operator = q @ upper @ q.conj().T
    cap = float(
        jax.jit(lambda key: block_stability_limit(lambda g: operator @ g, (5,), key))(
            jax.random.key(4)
        )
    )
    first_exit = min(crossing(complex(v)) for v in modes[1:4])
    assert 0.85 * first_exit <= cap <= first_exit

    # Slow operator with h* > 5 must not be clamped to tau <= 1.
    slow_modes = jnp.array([0.0, -0.4, 0.5j], dtype=jnp.complex128)
    slow_op = jnp.diag(slow_modes)
    slow_cap = float(
        jax.jit(lambda key: block_stability_limit(lambda g: slow_op @ g, (3,), key))(
            jax.random.key(7)
        )
    )
    slow_exit = min(crossing(complex(v)) for v in slow_modes[1:])
    assert slow_exit > 5.0
    assert 0.85 * slow_exit <= slow_cap <= slow_exit


def test_filtered_probe_on_stationary_operator_is_finite():
    import jax.numpy as jnp

    from gyaradax.solver.filtered_probe import block_stability_limit

    cap = jax.jit(lambda: block_stability_limit(jnp.zeros_like, (5,), jax.random.key(42)))()
    assert 0 < float(cap) < np.inf
