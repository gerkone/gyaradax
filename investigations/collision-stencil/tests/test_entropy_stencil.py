"""The packed entropy-flux stencil, applied by the solver, against its sparse flux form."""
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototype"))

from collision_entropy import flux_rows  # noqa: E402
from collision_packed import packed_coefficients  # noqa: E402
from gyaradax.core.params import GKParams  # noqa: E402
from gyaradax.geometry import compute_geometry  # noqa: E402
from gyaradax.operators.collisions import collision_frequencies, collision_term, precompute_collisions  # noqa: E402


def case(closed, radial):
    geom = compute_geometry(q=1.4, shat=0.1592, eps=0.1, ns=4, nkx=1, nky=1, nvpar=16, nmu=8,
                            vpar_max=4.0, kxmax=0.0, krhomax=0.0, Rref=1.0)
    p = GKParams(adiabatic_electrons=True, collisions=True, coll_freq_override=True, coll_freq=0.05,
                 coll_mass_conserve=closed, coll_pitch_angle=True, coll_en_scatter=radial,
                 coll_friction=radial)
    pre = {**precompute_collisions(geom, p), **packed_coefficients(geom, p)}
    return geom, p, pre


def plane(geom, k):
    B = float(geom["bn"][k])
    x = np.asarray(geom["vpgr"])
    r = np.sqrt(2 * B * np.asarray(geom["mugr"]))
    fm = (np.exp(-x[:, None] ** 2 - r**2) / np.pi**1.5).ravel()
    w = (np.outer(geom["intvp"], geom["intmu"]) * B).ravel()
    return x, r, fm, w


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("radial", [True, False])
def test_packed_stencil_matches_flux_form_and_dissipates(closed, radial):
    geom, p, pre = case(closed, radial)
    nv, nm, ns = len(geom["vpgr"]), len(geom["mugr"]), len(geom["bn"])
    rng = np.random.default_rng(0)
    f = rng.normal(size=(nv, nm, ns, 1, 1)) + 1j * rng.normal(size=(nv, nm, ns, 1, 1))
    out = np.asarray(collision_term(f, p, pre))
    rate = float(np.asarray(collision_frequencies(p)[1])[0][0])
    for k in range(ns):
        x, r, fm, w = plane(geom, k)
        rows = flux_rows(x, r, rate, 1.0, radial, closed)
        h = f[:, :, k, 0, 0].ravel() / fm
        expected = -(rows.T @ (rows @ h)) / w
        np.testing.assert_allclose(out[:, :, k, 0, 0].ravel(), expected, rtol=1e-10, atol=1e-14)
        work = np.vdot(w * h, out[:, :, k, 0, 0].ravel()).real
        np.testing.assert_allclose(work, -np.linalg.norm(rows @ h) ** 2, rtol=1e-10)
        assert work <= 0


def test_closed_grid_annihilates_maxwellian_and_conserves_density():
    geom, p, pre = case(closed=True, radial=True)
    nv, nm, ns = len(geom["vpgr"]), len(geom["mugr"]), len(geom["bn"])
    fm = np.stack([plane(geom, k)[2].reshape(nv, nm) for k in range(ns)], axis=-1)[..., None, None]
    assert np.max(np.abs(np.asarray(collision_term(fm, p, pre)))) < 1e-15 * np.max(fm)
    rng = np.random.default_rng(1)
    f = rng.normal(size=fm.shape)
    out = np.asarray(collision_term(f, p, pre))
    for k in range(ns):
        w = plane(geom, k)[3]
        assert abs(np.dot(w, out[:, :, k, 0, 0].ravel())) < 1e-12 * np.dot(w, np.abs(out[:, :, k, 0, 0]).ravel())
