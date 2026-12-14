"""C3. Test the production velocity stencil against an independent radial evolution."""

import argparse
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import gammainc

from gyaradax.core.jax_config import enable_x64
from gyaradax.core.params import GKParams
from gyaradax.geometry.grids import _build_velocity_grids
from gyaradax.operators.collisions import collision_term, precompute_collisions

TIMES = np.array([0, 0.5, 1, 2, 4, 8, 16, 32, 64], float)


def shell(u):
    return np.exp(-(((u - 3) / 0.35) ** 2))


@lru_cache(maxsize=2)
def radial(n):
    """Finite volumes on speed shells with zero flux at 0 and 8, exact in time.

    Write f = exp(-u²) h. The radial flux is then proportional to h', and
    the cumulative Maxwellian probability P(3/2,u²) gives 2 u³ D_uu.
    """
    du = 8 / n
    u = (np.arange(n) + 0.5) * du
    face = np.arange(1, n) * du
    fm = np.exp(-(u**2))
    mass = u**2 * du * fm
    conductance = np.exp(-(face**2)) * gammainc(1.5, face**2) / (2 * face * du)
    diagonal = -(np.r_[0, conductance] + np.r_[conductance, 0]) / mass
    eig, vec = eigh_tridiagonal(diagonal, conductance / np.sqrt(mass[1:] * mass[:-1]))
    coeff = vec.T @ (np.sqrt(mass) * shell(u) / fm)
    trace = ((np.exp(TIMES[:, None] * eig) * coeff) @ vec.T) * fm / np.sqrt(mass)
    return u, trace


def moments(u, weight, f):
    density = f @ weight
    mean = f @ (weight * u) / density
    energy = f @ (weight * u**2) / density
    return np.stack((density, mean, energy, np.sqrt(energy - mean**2)), axis=-1)


def run(nv, nr, box, closed, output):
    p = GKParams(
        collisions=True,
        coll_freq_override=True,
        coll_freq=1.0,
        coll_mass_conserve=closed,
        parallel_closure="sbp_4_2_linked",
        disp_par=0.0,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
    )
    v, mu, dv, dm = _build_velocity_grids(nv, nr, box)
    # A single nonzero perpendicular Fourier component. Only its collision RHS is active.
    geom = {"vpgr": v, "mugr": mu, "dvp": dv[0], "bn": jnp.ones(1), "krho": jnp.array([0.3])}
    pre = precompute_collisions(geom, p)
    bound = float(abs(pre.stencil).sum(axis=0).max())
    z = np.asarray(v)[:, None]
    u = np.sqrt(z**2 + 2 * np.asarray(mu))
    w = np.asarray(dv[:, None] * dm).ravel()
    f0 = jnp.asarray(shell(u))[..., None, None, None]

    def rhs(f):
        return collision_term(f, p, pre)

    @jax.jit
    def advance(f, steps, dt):
        def step(_, y):
            a = rhs(y)
            b = rhs(y + 0.5 * dt * a)
            c = rhs(y + 0.5 * dt * b)
            d = rhs(y + dt * c)
            return y + dt / 6 * (a + 2 * (b + c) + d)

        return jax.lax.fori_loop(0, steps, step, f)

    n = max(1, int(np.ceil(0.5 * bound / 2)))
    histories = []
    for steps in (n, 2 * n):
        y = f0
        data = [np.asarray(y).ravel()]
        for interval in np.diff(TIMES):
            y = advance(y, int(steps * interval * 2), 0.5 / steps)
            data.append(np.asarray(y).ravel())
        histories.append(np.array(data))
    coarse, fine = histories
    speed, ref = radial(2048)
    sample = np.stack([np.interp(u.ravel(), speed, row) for row in ref])
    m = moments(u.ravel(), w, fine)
    exact = moments(speed, 4 * np.pi * speed**2 * speed[0] * 2, ref)
    small, low = radial(1024)
    check = moments(small, 4 * np.pi * small**2 * small[0] * 2, low)
    p2 = (1.5 * (z / u) ** 2 - 0.5).ravel()
    result = {
        "times": TIMES,
        "velocity": u,
        "weights": w,
        "trace": fine,
        "reference": sample,
        "moments": m,
        "exact": exact,
        "ref_delta": abs(check / exact - 1),
        "l1": abs(fine - sample) @ w / exact[0, 0],
        "temporal": abs(coarse - fine) @ w / m[0, 0],
        "quadrupole": fine @ (w * p2) / m[:, 0],
        "dt": 0.25 / n,
        "negative": np.maximum(-fine, 0) @ w / m[0, 0],
    }
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ArithmeticError("nonfinite C3 trace")
    name = f"C3_{nv}_{nr}_{box:g}_{int(closed)}"
    np.savez(output / name, **result)
    print(
        name,
        "max moment errors",
        abs(m / exact - 1).max(0),
        "L1",
        result["l1"].max(),
        "temporal",
        result["temporal"].max(),
        "min",
        fine.min(),
        flush=True,
    )


if __name__ == "__main__":
    enable_x64()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(jax.devices(), jax.default_backend(), flush=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError("C3 campaign requires a GPU")
    for nv, nr, box in [
        (32, 12, 4.5),
        (48, 24, 4.5),
        (96, 24, 4.5),
        (48, 48, 4.5),
        (96, 48, 4.5),
        (128, 64, 6),
        (64, 32, 3),
        (192, 96, 4.5),
        (288, 144, 4.5),
    ]:
        for closed in (True, False):
            run(nv, nr, box, closed, args.output)
