"""Splitting one kinetic ion must preserve the physical linear electromagnetic modes."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import eig

from gyaradax import init_f, prepare_solver
from tests.support.collisions import _geom, _kinetic_params


@pytest.mark.verification
@pytest.mark.parametrize("collisions", [False, True], ids=["collisionless", "collisional"])
@pytest.mark.parametrize(
    "closure,backend",
    [("native", "jax"), ("sbp_4_2", "jax"), pytest.param("native", "cuda", marks=pytest.mark.cuda)],
)
def test_split_ion_fields_and_eigenmode(closure, backend, collisions, record_property):
    geometry = _geom(ns=8, nvpar=4, nmu=2)
    params = replace(
        _kinetic_params(
            te=0.8, coll_freq=0.05, coll_mom_conservation=True, coll_ene_conservation=True
        ),
        collisions=collisions,
        beta=0.09,
        nlapar=True,
        nlbpar=True,
        non_linear=False,
        mixed_precision=False,
        parallel_closure=closure,
        backend="jax",
        dvp=float(geometry["dvp"]),
        sgr_dist=float(geometry["sgr_dist"]),
    )

    def stage(p):
        solver = prepare_solver(geometry, p)
        return jax.jit(lambda g: solver.ops.linear_stage(g, solver.geometry, p, plan=solver.plan))

    # Assemble the small unsplit operator from the production RHS. A lifted
    # eigenvector then tests both growth and frequency in the split solver.
    unsplit = stage(params)
    initial = init_f(geometry, finit="cosine3", params=params)
    basis = jnp.eye(initial.size, dtype=initial.dtype).reshape((-1, *initial.shape))
    slopes = jax.lax.map(lambda g: unsplit(g)[0], basis)
    matrix = np.asarray(slopes).reshape(initial.size, -1).T
    values, modes = eig(matrix)
    lead = np.argmax(values.real)
    mode = jnp.asarray(modes[:, lead].reshape(initial.shape))
    eigenvalue = values[lead]
    record_property("unsplit_eigenvalue", str(eigenvalue))

    # Independent perturbations of both species probe all field moments.
    rng = np.random.default_rng(42)
    g = jnp.asarray(rng.normal(size=initial.shape) + 1j * rng.normal(size=initial.shape))
    expected, *fields = unsplit(g)
    assert all(np.linalg.norm(field) > 1e-8 for field in fields)
    indices = jnp.array([0, 0, 1])
    split_species = {
        key: getattr(params, key)[indices] for key in ("mas", "tmp", "signz", "vthrat", "rlt", "rln")
    }
    normalized = init_f(geometry, finit="cosine3", params=params, normalize_per_toroidal_mode=True)
    for fraction in (0.25, 0.6):
        split = replace(
            params, **split_species, backend=backend, fused_linear=backend == "cuda",
            de=jnp.array([fraction, 1 - fraction, 1.0]),
        )
        split_initial = init_f(
            geometry, finit="cosine3", params=split, normalize_per_toroidal_mode=True
        )
        np.testing.assert_allclose(split_initial, normalized[indices], rtol=2e-12, atol=2e-12)
        split_stage = stage(split)
        actual, *split_fields = split_stage(g[indices])
        for a, b in zip(split_fields, fields, strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(actual, expected[indices], rtol=2e-12, atol=2e-12)

        lifted = mode[indices]
        slope = split_stage(lifted)[0]
        residual = np.linalg.norm(slope - eigenvalue * lifted) / np.linalg.norm(eigenvalue * lifted)
        record_property(f"relative_mode_residual_{fraction}", float(residual))
        assert residual < 2e-10
