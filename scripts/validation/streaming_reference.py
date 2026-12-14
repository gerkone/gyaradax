"""C6 weak-collision diagnostic. Resolve streaming beyond the collision basis.

Only the collision term is Galerkin truncated. Represent parallel streaming on
an independent Maxwellian quadrature whose recurrence time exceeds the trace.
The omitted high-order collision response is tested by changing basis order.
"""

import argparse
from math import factorial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import eval_hermitenorm

from gyaradax.core.jax_config import enable_x64
from scripts.validation import landau_reference as ref
from scripts.validation.landau_run import MASS, WAVE_TIMES, sound


@jax.jit
def integrate(k, speed, basis, indices, h, observer, constraints, steps):
    def expand(c):
        return jnp.pad(c, ((0, 0), (0, 1)))[:, indices] @ basis.T

    def contract(y):
        return (y @ basis).reshape(2, -1)[:, indices.argsort(axis=None)[: k.shape[0] // 2]].ravel()

    def rhs(y):
        free = -1j * speed * y
        rate = free - expand((k @ contract(y)).reshape(2, -1))
        return rate - (constraints.T @ (constraints @ rate.ravel())).reshape(rate.shape)

    def advance(_, y):
        dt = WAVE_TIMES[1] / steps
        a = rhs(y)
        b = rhs(y + (dt / 2) * a)
        c = rhs(y + (dt / 2) * b)
        d = rhs(y + dt * c)
        return y + dt / 6 * (a + 2 * (b + c) + d)

    def sample(y, _):
        return jax.lax.fori_loop(0, steps, advance, y), observer @ contract(y)

    return jax.lax.scan(sample, h.astype(complex), None, length=len(WAVE_TIMES))[1]


def solve(out, me, nu, order, refinement):
    k = nu * np.load(out / f"reference_{me}_{order}.npy")
    nr = order // 2 + 1
    idx = ref.modes(order)
    n = len(idx)
    # Padded columns of the total-degree triangle are identically zero.
    indices = np.full((nr, order + 1), n)
    for i, (p, j) in enumerate(idx):
        indices[j, p] = i
    count = (256 if me >= 0.04 else 1280) * refinement
    dz = 24 / count
    z = (np.arange(count) - (count - 1) / 2) * dz
    basis = np.stack(
        [
            eval_hermitenorm(i, np.sqrt(2) * z) / np.sqrt(float(factorial(i)))
            for i in range(order + 1)
        ],
        axis=1,
    )
    basis *= np.sqrt(np.exp(-z * z) * dz / np.sqrt(np.pi))[:, None]
    np.testing.assert_allclose(basis.T @ basis, np.eye(order + 1), atol=1e-12)
    speed = z[None, None, :] / np.sqrt(np.array([1.0, me]))[:, None, None]
    h, diagnostic = sound(me, order)

    def expand(x):
        return np.pad(x.reshape(2, n), ((0, 0), (0, 1)))[:, indices] @ basis.T

    charge = expand(diagnostic[0] - diagnostic[3])
    constraints = np.stack([charge.ravel(), (charge * speed).ravel()])
    constraints /= np.linalg.norm(constraints, axis=1)[:, None]
    steps = max(4, int(np.ceil((abs(speed).max() + np.linalg.norm(k, np.inf)) * WAVE_TIMES[1] * 2)))
    return np.asarray(
        integrate(k, speed, basis, indices, expand(h), diagnostic, constraints, steps * refinement)
    )


if __name__ == "__main__":
    enable_x64()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mass", type=float, nargs="+", default=MASS)
    parser.add_argument("--orders", type=int, nargs="+", default=[18, 22, 26])
    args = parser.parse_args()
    print(jax.devices(), jax.default_backend(), flush=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError("Reference campaign requires a GPU")
    for me in args.mass:
        for nu in [0.01, 0.1]:
            for order in args.orders:
                if not (args.output / f"reference_{me}_{order}.npy").exists():
                    raise FileNotFoundError((me, order))
                a = solve(args.output, me, nu, order, 1)
                b = solve(args.output, me, nu, order, 2)
                print(me, nu, order, "refinement", abs(a - b).max(0), flush=True)
                np.savez(
                    args.output / f"extended_{me}_{nu}_{order}", trace=b, coarse=a, times=WAVE_TIMES
                )
