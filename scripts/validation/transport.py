"""Nonlinear Cyclone ITG calibration with a projected SBP free-energy budget."""

import argparse
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.core.params import GKParams
from gyaradax.diagnostics.fluxes import calculate_fluxes
from gyaradax.geometry import compute_geometry
from gyaradax.operators import sbp_parallel as sp
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.solver.initialization import init_f
from gyaradax.solver.rk4 import default_state, gkstep_single
from scripts.validation.common import save_npz
from scripts.validation.minimum import STRENGTHS, TURN


def chain_projection(sbp):
    """Apply one weighted cosine transform per chain length, batched over chains."""
    plus, minus = np.asarray(sbp.plus), np.asarray(sbp.minus)
    nx, ny = plus.shape
    w = np.ravel(sbp.norm)
    ns = len(w)
    chains = defaultdict(list)
    for y in range(1, ny):
        seen = set()
        for start in np.where(minus[:, y] < 0)[0]:
            chain = []
            x = start
            while x >= 0:
                if x in seen:
                    raise ValueError("Invalid open chain")
                seen.add(x)
                chain.append((y - 1) * nx + x)
                x = plus[x, y]
            chains[len(chain)].append(chain)
        if len(seen) != nx:
            raise ValueError("Expected open nonzonal twist-and-shift chains")

    indices, groups = [], []
    frequencies = np.empty((ny - 1, nx * ns))
    for blocks, batch in sorted(chains.items()):
        length = blocks * ns
        idx = (np.array(batch)[..., None] * ns + np.arange(ns)).reshape(-1, length)
        indices.append(idx.ravel())
        theta = np.pi * np.arange(length) / length
        waves = np.cos(np.outer(np.arange(length) + 0.5, theta))
        q = np.linalg.qr(np.sqrt(np.tile(w, blocks))[:, None] * waves)[0]
        frequencies.flat[idx.ravel()] = np.tile(np.arange(length) / blocks, len(batch))
        groups.append((idx.size, jnp.asarray(q), jnp.asarray(theta >= TURN)))
    order = np.concatenate(indices)
    inverse = jnp.asarray(np.argsort(order))
    order = jnp.asarray(order)

    def project(z):
        packed = z.reshape(len(order), -1)[order]
        high, power = [], []
        offset = 0
        for size, q, mask in groups:
            samples = packed[offset : offset + size].reshape(-1, len(q), packed.shape[-1])
            coeff = q.T @ samples
            power.append(jnp.sum(abs(coeff) ** 2, axis=-1).ravel())
            filtered = q @ (mask[:, None] * coeff)
            high.append(filtered.reshape(size, -1))
            offset += size
        spectrum = jnp.concatenate(power)[inverse].reshape(frequencies.shape)
        return spectrum, jnp.concatenate(high)[inverse].reshape(z.shape)

    return project, frequencies


def diagnostic(g, p, pre, ops):
    sbp = pre.sbp
    project, frequencies = chain_projection(sbp)
    mass = sbp.mass
    metric = mass * sbp.norm
    column = sbp.maxwell * pre.species.bessel
    row = pre.fields.field_vp * pre.fields.phi_mu_weight / sp._field_diagonal(pre, p)
    root = jnp.sqrt(1 + jnp.sum(column * row, axis=(0, 1)))

    def whiten(f):
        # Nonzonal H = I + column @ row. Apply its positive metric square root.
        z = f + column * (jnp.sum(row * f, axis=(0, 1)) / (1 + root))
        z = (jnp.sqrt(metric) * z)[..., 1:]
        return z.transpose(4, 3, 2, 0, 1).reshape(*frequencies.shape, -1)

    def dot(a, b):
        return jnp.vdot(a, b).real

    def observe(f):
        linear, phi, _, _ = ops.linear_stage(f, g, p, pre)
        nl = ops.nonlinear_term_iii(f, phi, g)
        h = f + column * phi
        up = sp._upwind_rate(sbp.amplitude * h, sbp)
        z = whiten(f)
        spectrum, high = project(z)
        particle, heat, _ = calculate_fluxes(pre.geom_tensors, f, phi)
        # One half for the quadratic energy cancels ky>0 multiplicity.
        energy = (metric * (h.conj() * f).real).sum(axis=(0, 1, 2, 3))
        power = (metric * (h.conj() * up).real).sum(axis=(0, 1, 2, 3))
        return {
            "spectrum": spectrum,
            "heat": heat,
            "particle": particle,
            "zonal": energy[0] / 2,
            "nonzonal": energy[1:].sum(),
            "high": dot(high, high),
            "linear_high": 2 * dot(high, whiten(linear)),
            "nonlinear_high": 2 * dot(high, whiten(nl)),
            "sink_high": -2 * dot(high, whiten(up)),
            "sink": -power[0] - 2 * power[1:].sum(),
            "metric_error": dot(z, z) - energy[1:].sum(),
        }

    return observe, frequencies


def experiment(ns, nx, ny, nv, mu, rlt, dt, stride):
    geom = {
        "ns": ns,
        "nkx": nx,
        "nky": ny,
        "nvpar": nv,
        "nmu": mu,
        "vpar_max": 3.0,
        "q": 1.4,
        "shat": 0.78,
        "eps": 0.19,
        "Rref": 1.0,
        "geom_type": "s-alpha",
        "krhomax": 0.1 * (ny - 1),
        "ikxspace": 3,
    }
    g = compute_geometry(**geom)
    p = GKParams(
        parallel_closure="sbp_4_2_linked",
        sbp_damping="upwind",
        disp_par=0.0,
        rlt=rlt,
        rln=2.2,
        non_linear=True,
        mixed_precision=False,
        dt=dt,
        dvp=float(g["dvp"]),
        sgr_dist=float(g["sgr_dist"]),
    )
    pre = stage_coefficients(g, p)
    ops = create_ops(pre, p)
    initial = init_f(g, finit="cosine3", amp_init_real=0.01)
    state = default_state(ny)
    observe, frequencies = diagnostic(g, p, pre, ops)

    @jax.jit
    def advance(f, eps):
        params = replace(p, disp_par=eps)

        def step(carry, _):
            u, limit = carry
            u, out, _ = gkstep_single(u, g, params, state, pre, ops, dt_override=dt)
            return (u, jnp.minimum(limit, out[1][2])), None

        (f, limit), _ = jax.lax.scan(step, (f, jnp.inf), None, length=stride)
        return f, dict(observe(f), nl_limit=limit)

    return initial, advance, geom, frequencies


def seed_phases(nx, ny, seed):
    """Fixed low-k support on every grid, ordered by signed kx and positive ky."""
    if nx < 15 or nx % 2 == 0 or ny < 8:
        raise ValueError("Phase ensemble requires odd nx >= 15 and ny >= 8")
    phase = np.zeros((nx, ny), complex)
    phase[nx // 2 - 7 : nx // 2 + 8, 1:8] = np.exp(
        2j * np.pi * np.random.default_rng(seed).random((15, 7))
    )
    return phase


def integrate(path, f, advance, frequencies, meta):
    """Publish atomic diagnostic snapshots. Only a full history can enter selection."""
    eps, dt = meta["strength"], meta["dt"]
    data = []
    for i in range(1, meta["samples"] + 1):
        f, obs = advance(f, jnp.array(eps))
        obs = jax.device_get(obs)
        if i == 1 or i % 10 == 0:
            scalars = {k: float(v) for k, v in obs.items() if k != "spectrum"}
            print(time.ctime(), meta["seed"], eps, i, scalars, flush=True)
        if not all(np.isfinite(v).all() for v in obs.values()) or obs["nl_limit"] < dt:
            raise RuntimeError(f"Unstable history at {path}, sample {i}")
        data.append(obs)
        if i == meta["samples"] or i == 1 or i % 80 == 0:
            save_npz(
                path,
                meta,
                frequencies=frequencies,
                t=np.arange(1, i + 1) * meta["stride"] * dt,
                **{k: np.stack([o[k] for o in data]) for k in obs},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ns", type=int, required=True)
    parser.add_argument("--strengths", type=float, nargs="+", default=STRENGTHS)
    parser.add_argument("--rlt", type=float, default=6.9)
    parser.add_argument("--grid", nargs=4, type=int, default=(15, 8, 12, 6))
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--samples", type=int, default=480)
    parser.add_argument("--seeds", nargs="+", type=int, help="Random phases on shared modes")
    a = parser.parse_args()
    if a.stride < 1 or a.samples < 1 or a.dt <= 0 or not np.isfinite([a.rlt, a.dt]).all():
        parser.error("Expected positive sampling settings and a finite drive")
    if not all(np.isfinite(eps) and eps >= 0 for eps in a.strengths):
        parser.error("Expected finite nonnegative strengths")
    if a.seeds and (min(a.seeds) < 0 or len(set(a.seeds)) != len(a.seeds)):
        parser.error("Expected distinct nonnegative seeds")
    print(jax.devices(), a, flush=True)
    initial, advance, geom, frequencies = experiment(a.ns, *a.grid, a.rlt, a.dt, a.stride)
    for seed in a.seeds or [None]:
        directory, f = a.directory, initial
        if seed is not None:
            directory /= f"seed{seed}"
            f = initial * jnp.asarray(seed_phases(*a.grid[:2], seed))
        for eps in a.strengths:
            meta = {
                "geometry": geom,
                "rlt": a.rlt,
                "dt": a.dt,
                "stride": a.stride,
                "strength": eps,
                "samples": a.samples,
                "seed": seed,
                "device": jax.devices()[0].device_kind,
            }
            integrate(directory / f"n{a.ns}-e{eps:g}.npz", f, advance, frequencies, meta)


if __name__ == "__main__":
    main()
