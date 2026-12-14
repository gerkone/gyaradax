"""Double-single tables for the electrostatic CUDA stencil (``linear_arith="ds"``).

Every real coefficient table of the electrostatic linear RHS is stored as
interleaved float32 (hi, lo) pairs with hi + lo equal to the float64 value to
about 48 bits. The vpar stencil and drive coefficients are folded on the host
into ``ds_wvp``, ``ds_drive_a`` and ``ds_drive_b``.
"""

import jax
import jax.numpy as jnp

from gyaradax.backends.cuda.tables import ElectrostaticTables, electrostatic_tables


def ds_pairs(x) -> jnp.ndarray:
    """Split float64 values into (..., 2) float32 (hi, lo) pairs."""
    x = jnp.asarray(x, dtype=jnp.float64)
    bits = jax.lax.bitcast_convert_type(x, jnp.uint64)
    # round to 24 significant bits on the integer bits
    hi64 = jax.lax.bitcast_convert_type(
        (bits + jnp.uint64(1 << 28)) & jnp.uint64(0xFFFFFFFFE0000000), jnp.float64
    )
    return jnp.stack([hi64.astype(jnp.float32), (x - hi64).astype(jnp.float32)], axis=-1)


def ds_tables(pre, disp_vp: float, drive_scale: float) -> ElectrostaticTables:
    """Split the same real tables used by the FP64 kernel at precompute time."""
    taps, bessel = pre.native.streaming.s_t7_tab, pre.species.bessel
    shape = taps.shape[-5:-2] + bessel.shape[-2:]
    if taps.ndim == 6:
        shape = (max(taps.shape[0], bessel.shape[0]), *shape)
    tables = electrostatic_tables(pre, shape, disp_vp, drive_scale, pre.collisions is not None)
    return jax.tree.map(ds_pairs, tables)
