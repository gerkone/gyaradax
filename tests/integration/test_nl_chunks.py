"""Compare batched and velocity-chunked FFT brackets and their adaptive trajectories."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from gyaradax import load_config
from gyaradax.backends import create_ops
from gyaradax.backends.jax import spectral
from gyaradax.core.params import gkparams_from_config
from gyaradax.geometry import compute_geometry_from_config
from gyaradax.operators.fields import _compute_fields
from gyaradax.operators.precompute import _linear_coefficients, linear_precompute
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.solver import rk4
from tests.support.cases import config_path, noisy_case

GRID = {"nvpar": 8, "nmu": 2, "ns": 8, "nkx": 11, "nky": 5}

CASES = {
    "kinetic_es": ("em/nl_em_waltz_b01.yaml", {"nlapar": False, "beta": 0.0}),
    "kinetic_apar_bpar": ("em/nl_em_waltz_b01.yaml", {"nlbpar": True}),
    "kinetic_bpar": ("em/nl_em_waltz_b01.yaml", {"nlapar": False, "nlbpar": True}),
    "adiabatic_apar": (
        "adiabatic/nonlinear/itg_high_shear.yaml",
        {"non_linear": True, "nlapar": True, "beta": 0.002},
    ),
}


def _setup(name, mixed_precision):
    cfg_name, overrides = CASES[name]
    df, geometry, params, state = noisy_case(
        cfg_name, GRID, overrides, seed=5, backend="jax", mixed_precision=mixed_precision
    )
    return df, geometry, params, state, linear_precompute(geometry, params)


@pytest.mark.parametrize("mixed", [True, False])
def test_kinetic_fft_batching(mixed):
    """Trace the benchmark without allocating its distribution or FFT workspace."""
    cfg = load_config(config_path("kinetic/nonlinear/benchmark.yaml"))
    params = gkparams_from_config(
        cfg, backend="jax", parallel_closure="sbp_4_2", mixed_precision=mixed
    )
    geom = species_geometry(compute_geometry_from_config(cfg), params)
    pre = jax.eval_shape(lambda: _linear_coefficients(geom, params))
    shape = np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape)
    df = jax.ShapeDtypeStruct(shape, np.complex128)
    phi = jax.ShapeDtypeStruct(shape[-3:], np.complex128)

    def apply(f, p, coeff):
        return create_ops(coeff, params).nonlinear_term_iii(f, p, geom)

    code = jax.make_jaxpr(apply)(df, phi, pre)
    # the FP64 batch exceeds the workspace budget and loops over species
    loops = [eq.params["length"] for eq in code.jaxpr.eqns if eq.primitive.name == "scan"]
    assert loops == ([] if mixed else [shape[0]])


@pytest.mark.parametrize("override", ["bessel", "chi_correction"])
@pytest.mark.parametrize("budget", [1, spectral._NL_CHUNK_BYTES], ids=["chunked", "batched"])
def test_bracket_rejects_mismatched_vpar(monkeypatch, override, budget):
    df, geometry, params, _, pre = _setup("kinetic_es", mixed_precision=False)
    ops = create_ops(pre, params)
    monkeypatch.setattr(spectral, "_NL_CHUNK_BYTES", budget)
    bad = df[:, :4].real if override == "bessel" else df[:, :4]
    with pytest.raises(ValueError, match=rf"{override}.*vpar.*1 or 8.*got 4"):
        ops.nonlinear_term_iii(df, df[0, 0, 0], geometry, **{override: bad})


@pytest.mark.parametrize("use_z2z", [False, True], ids=("r2c", "z2z"))
@pytest.mark.parametrize(
    "mixed_precision,bitwise",
    [
        pytest.param(False, False, id="fp64-roundoff"),
        pytest.param(False, True, id="fp64-bitwise", marks=pytest.mark.gpu),
        pytest.param(True, True, id="mixed-bitwise"),
    ],
)
@pytest.mark.parametrize("name", list(CASES))
def test_chunked_bracket_matches_batched(monkeypatch, name, mixed_precision, use_z2z, bitwise):
    df, geometry, params, _, pre = _setup(name, mixed_precision)
    phi, apar, bpar = _compute_fields(df, geometry, params, pre)
    out = []
    for budget in (spectral._NL_CHUNK_BYTES, 1):
        monkeypatch.setattr(spectral, "_NL_CHUNK_BYTES", budget)
        ops = create_ops(pre, replace(params, use_z2z=use_z2z))
        nl = jax.jit(
            lambda d, p, a, b, ops=ops: ops.nonlinear_term_iii(d, p, geometry, apar=a, bpar=b)
        )
        out.append(np.asarray(nl(df, phi, apar, bpar)))
    assert np.linalg.norm(out[0]) > 0.0
    if bitwise:
        np.testing.assert_array_equal(out[1], out[0])
    else:
        # CPU XLA can fuse the FP64 A_parallel correction differently across a
        # loop boundary. Bound absolute roundoff even for nearly cancelling modes.
        scale = np.max(np.abs(out[0]))
        np.testing.assert_allclose(out[1], out[0], rtol=0, atol=32 * np.finfo(float).eps * scale)


@pytest.mark.parametrize("name", ["kinetic_apar_bpar", "adiabatic_apar"])
def test_chunked_bracket_trajectory_is_bitwise(monkeypatch, name):
    df, geometry, params, state, pre = _setup(name, mixed_precision=True)
    params = replace(params, adaptive_dt=True)
    out = []
    for budget in (spectral._NL_CHUNK_BYTES, 1):
        monkeypatch.setattr(spectral, "_NL_CHUNK_BYTES", budget)
        # The byte budget is a trace-time global, absent from the JIT cache key.
        rk4._gksolve.clear_cache()
        final_df, _, _, dt_info = rk4.gksolve(
            df, geometry, params, state, n_steps=5, pre=pre, return_dt_info=True
        )
        out.append((np.asarray(final_df), np.asarray(dt_info["dt_used"])))
    rk4._gksolve.clear_cache()
    np.testing.assert_array_equal(out[1][0], out[0][0])
    np.testing.assert_array_equal(out[1][1], out[0][1])
