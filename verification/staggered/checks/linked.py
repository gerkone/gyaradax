"""Equilibrium and nodal samples for the linked field-line identities."""

import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from verification import orbit_theory as ot
from verification.staggered import quadrature


def geometry(ns, nv, nmu, model, shear):
    """Build closed zonal lines and linked nonzonal lines."""
    g = compute_geometry(
        ot.Q,
        shear,
        ot.EPS,
        ns,
        3,
        3,
        nv,
        nmu,
        krhomax=0.3,
        **({"ikxspace": 1} if shear else {"kxmax": 0.6}),
        vpar_max=4.0,
        geom_type=model,
        **({"kappa": ot.KAPPA} if model == "miller" else {}),
    )
    return quadrature(g)


def parameters(fields, me, rotation, *, collisions):
    """Select an undriven equilibrium with independently switchable magnetic fields."""
    species = {"rln": 0.0, "rlt": 0.0}
    if fields != "adiabatic":
        mass = jnp.array([1.0, me])
        species = {
            "adiabatic_electrons": False,
            "mas": mass,
            "vthrat": 1 / jnp.sqrt(mass),
            "de": jnp.ones(2),
            "tmp": jnp.ones(2),
            "signz": jnp.array([1.0, -1.0]),
            "rlt": jnp.zeros(2),
            "rln": jnp.zeros(2),
        }
    return GKParams(
        backend="jax",
        sbp_disp=0.0,
        sbp_origin="frozen",
        disp_x=0.0,
        disp_y=0.0,
        disp_vp=0.0,
        non_linear=True,
        vcor=rotation,
        mixed_precision=False,
        beta=0.01,
        nlapar="A" in fields,
        nlbpar="B" in fields,
        collisions=collisions,
        coll_mass_conserve=True,
        coll_freq_override=True,
        coll_freq=0.03,
        coll_en_scatter=True,
        coll_friction=True,
        **species,
    )


def sample(op, rng):
    """Sample a projected state with Hermitian symmetry on the zonal plane."""
    raw = []
    for shape, grid in zip(op.shapes, op.grids, strict=True):
        x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        x[..., 0] += x[..., ::-1, 0].conj()
        raw.append(x * grid.fm)
    return op.project(raw)


def inner(x, y):
    return sum(np.vdot(a, b) for a, b in zip(x, y, strict=True))


def face_jump(op, odd):
    """Return the largest relative mismatch between the two copies of a linked face."""
    faces = np.asarray(odd)
    jumps = (np.max(abs(faces[..., -1, k, j] - faces[..., 0, r, j])) for k, r, j in op.links)
    return max(jumps, default=0.0) / np.max(abs(faces))
