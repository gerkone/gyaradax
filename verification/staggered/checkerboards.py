"""Staggered checkerboards on periodic and open field lines."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import block_diag

from gyaradax.backends.jax.spectral import bracket
from verification import checkerboard as cb
from verification import coupling, orbit_run, sbp_slab, wave_run, wave_theory
from verification import kinetic_checkerboard as kc
from verification import orbit_theory as ot
from verification.checkerboard_theory import Chain as DiagnosticChain
from verification.checkerboard_theory import Polarizations, charge_response
from verification.parallel import response

from .chain import Chain, dense
from .evolution import budgets, summary
from .grid import quadrature, split, unfold
from .operator import Reference


def unpack(x):
    """Expand the checkerboard suite's packed right-face samples on a periodic turn."""
    e, o = split(x)
    return e, jnp.concatenate((o[..., -1:, :, :], o), axis=-3)


def pack(state, nv):
    e, o = state
    return unfold(e, 1, nv) + unfold(o[..., 1:, :, :], -1, nv)


class PeriodicDiagnostics(DiagnosticChain):
    """Use the actual closed gradient and quadrature for the checkerboard diagnostics."""

    def __post_init__(self):
        super().__post_init__()
        grid = Chain(self.ns, self.blocks, True)
        self.norm = grid.wc / self.ns
        self.q = dense(grid.q, grid.n)


class Checkerboards:
    """Adapt the shared reference to the registered checkerboard probes."""

    geometry = staticmethod(quadrature)
    axis_correction = True

    def __init__(self, n, velocity_damping):
        self.chain = PeriodicDiagnostics(n)
        self.velocity_damping = velocity_damping

    def driven(self, g, p, pre, dt, substeps):
        op = Reference(
            g,
            p,
            spatial_damping=0.0,
            velocity_damping=self.velocity_damping,
            constrain_origin=False,
        )

        def potential(u):
            return op.fields(*unpack(u))[0][0][:, 0, 0]

        def step(u):
            return pack(op.advance(unpack(u), dt, substeps)[0], op.nv)

        return potential, step

    @staticmethod
    def electrostatic(chain, form, k, me, scale, strength):
        _, _, _, b, polar = charge_response(k, me, 2, 1, 2.0)
        b = b.reshape(chain.size, 4)
        h = np.eye(4) + b[:, :, None] * b[:, None, :] / polar[:, None, None]
        v = np.diag([-1, 1, -1 / np.sqrt(me), 1 / np.sqrt(me)])
        even = np.kron(np.eye(2), np.ones((2, 2)) / 2)
        op = np.kron(chain.q, v @ even) - np.kron(chain.q.T, v @ (np.eye(4) - even))
        stage = -scale * chain.ns * op @ block_diag(*h)
        return b, polar, block_diag(*(b / polar[:, None])), stage, np.zeros_like(stage)

    def probe(self, chain, method, strength, point, grid, scale, states, shear=0.0):
        g, p, _ = wave_run.setup(point, grid, method, strength, 1, ffun=scale, shear=shear)
        g = quadrature(g)
        op = Reference(
            g,
            p,
            spatial_damping=0.0,
            velocity_damping=self.velocity_damping,
            constrain_origin=False,
        )

        def stage(u):
            x = u[..., None, None]
            state = unpack(x)
            phi = op.fields(*state)[0][0]
            rhs = pack(op.rhs(state, dissipative=False), op.nv)
            total = pack(op.rhs(state), op.nv)
            return phi[:, 0, 0], rhs[..., 0, 0], total[..., 0, 0]

        return tuple(map(np.asarray, jax.jit(jax.vmap(stage))(jnp.asarray(states, dtype=complex))))

    def modes(self):
        n = self.chain.size
        for label, k in (("constant", 0), ("resolved", 1), ("edge", n // 2)):
            theta = 2 * np.pi * k / n
            yield label, k, n * theta, np.exp(1j * theta * np.arange(n))

    @staticmethod
    def lift(velocity, profile):
        phase = np.exp(0.5j * np.angle(profile[1] / profile[0]))
        mirror = velocity[:, ::-1]
        return (velocity + mirror + phase * (velocity - mirror)) / 2

    @staticmethod
    def transfer(g, p):
        op = Reference(g, p, spatial_damping=0.0, velocity_damping=0.0, constrain_origin=False)

        def evaluate(u):
            state = unpack(u)
            rate = op.project(op.bracket.form(state, op.lift(state)[0]))
            return pack(rate, op.nv), op.fields(*rate)[0][0]

        return jax.jit(evaluate)


def carrier_gains(row, velocity_damping):
    """Predict the alternating CB1 launch from the exact finite velocity generator."""
    n, nv, nm, vmax = (row["grid"][k] for k in ("ns", "nvpar", "nmu", "vpmax"))
    slab = response.model("K7")
    ref = response.Discrete(slab, nv, nm, vmax)
    x = ref.velocity.reshape(nv, nm)
    r2 = ((np.arange(nm) + 0.5) * vmax / nm) ** 2
    launch = ref.fm * wave_theory.distribution(slab.point, wave_theory.frequency(slab.point), x, r2)
    launch = launch.reshape(nv, nm)
    even, odd = (launch + launch[::-1]) / 2, (launch - launch[::-1]) / 2
    # a right face carries the phase i relative to its centre at the cutoff
    initial = ref.mass * (even - 1j * odd).ravel()
    rate = ref.generator(n // 2) + velocity_damping * ref.velocity_loss(n // 2)
    z = row["dt"] * rate
    eye = np.eye(len(z))
    step = eye + z @ (eye + z / 2 @ (eye + z / 3 @ (eye + z / 4)))
    final = np.linalg.matrix_power(step, round(8 / row["dt"])) @ initial
    phi = [ref.field @ x for x in (initial, final)]
    power = [
        np.linalg.norm(x) ** 2 + ref.diagonal[0, 0] * abs(f[0]) ** 2
        for x, f in zip((initial, final), phi, strict=True)
    ]
    return {"phi_gain": abs(phi[1][0] / phi[0][0]), "energy_gain": power[1] / power[0]}


def periodic_waves(ns, blocks):
    """Probe the four wave polarizations on every cell of a uniform unfolded chain."""
    chain = PeriodicDiagnostics(ns, blocks)
    n = chain.size
    waves = Polarizations(axis_correction=True)
    g, p = sbp_slab.slab(n, kx=0.3, mass_ratio=0.04)
    g = quadrature(g)
    g["ffun"] = g["ffun"] / blocks
    op = Reference(
        g,
        replace(p, drive_scale=1.0),
        spatial_damping=0.0,
        velocity_damping=0.0,
        constrain_origin=False,
    )
    basis = jnp.asarray(waves.g.reshape(2, 2, 4, 4))

    def probe(index):
        x = (
            jnp.zeros((2, 2, 4, n, 3, 1), complex)
            .at[..., index % n, 2, 0]
            .set(basis[..., index // n])
        )
        state = unpack(x)
        (phi, apar, _), _, _ = op.fields(*state)
        y = pack(op.rhs(state), op.nv)
        return (
            y[..., 2, 0].reshape(-1, n),
            phi[:, 2, 0],
            apar[1:, 2, 0],
            jnp.max(abs(y[..., :2, 0])),
        )

    batch = jax.jit(jax.vmap(probe))
    data, phi, apar, leak = map(np.asarray, batch(jnp.arange(4 * n)))
    coeff = waves.project @ data
    gen = coeff.reshape(4 * n, 4 * n).T
    expected = waves.fields.T[:, None, :, None] * np.eye(n)[None, :, None, :]
    field = np.stack((phi, apar), axis=1).reshape(4, n, 2, n)
    rows = []
    even = np.kron(np.eye(2), np.ones((2, 2)) / 2)
    odd = np.eye(4) - even
    ref = -np.kron(np.diag(waves.c) @ even, chain.q) + np.kron(np.diag(waves.c) @ odd, chain.q.T)
    rows.append(
        {
            "case": "operator",
            "blocks": blocks,
            "closed": True,
            "decoupled": True,
            "imaginary": np.max(abs(gen.imag)),
            "field": np.max(abs(field - expected) / (1 + abs(expected))),
            "span": np.max(abs(data - waves.g @ coeff) / (ns + abs(data))),
            "leakage": np.max(leak),
            "central": np.max(abs(gen / ns - ref)),
            "damping": 0.0,
            "balance": np.max(abs(gen + gen.conj().T)) / ns,
        }
    )
    theta = 2 * np.pi * np.arange(n // 2 + 1) / n
    phase = np.exp(1j * theta[:, None] * np.arange(n))
    branches = []
    for i, c in enumerate(waves.c):
        lifted = (even[:, i] + np.exp(0.5j * theta[:, None]) * odd[:, i])[:, :, None] * phase[
            :, None, :
        ]
        rate = (lifted.reshape(-1, 4 * n) @ gen.T).reshape(lifted.shape)
        errors = np.max(abs(rate + 1j * c * ns * theta[:, None, None] * lifted), axis=(1, 2))
        damping = np.sum((rate * lifted.conj()).real, axis=(1, 2)) / n
        branches.append(
            {
                "c": c,
                "symbol_error": errors.max() / (abs(c) * ns),
                "decay_error": np.max(abs(damping)) / (1e-14 * abs(c) * ns),
            }
        )
        for k in [1, n // 2] if blocks == 1 else [1]:
            b = phase[k]
            matrix = np.einsum("a,iajb,b->ij", b.conj(), gen.reshape(4, n, 4, n), b) / n
            rot = even + np.exp(0.5j * theta[k]) * odd
            duration = (blocks if k == 1 else 10 / ns) / abs(c)
            times = np.linspace(0, duration, 17 if k == 1 else 41)
            path = kc._trace(rot.conj().T @ matrix @ rot, np.eye(4)[i], times)
            if k == 1:
                error = np.linalg.norm(path[-1] - np.eye(4)[i])
                rows.append(
                    {
                        "case": "CB4",
                        "c": c,
                        "blocks": blocks,
                        "transit_error": error,
                        "g": chain.diagnostics(path[-1, :, None] * b),
                    }
                )
            else:
                energy = abs(path) ** 2
                rows.append(
                    {
                        "case": "CB2",
                        "c": c,
                        "energy": energy[-1].sum(),
                        "other_peak": np.delete(energy, i, axis=1).sum(axis=1).max(),
                    }
                )
    if blocks == 1:
        rows.append({"case": "CB3", "branches": branches})
    return rows


def open_waves(ns, steps):
    """Check both electromagnetic packets using the coupled rate and its physical end work."""
    meta = orbit_run.configuration("P4", ns=ns, axis_correction=True)
    g, p, _ = orbit_run.setup(meta)
    op = Reference(g, p, spatial_damping=0.0, velocity_damping=0.0, constrain_origin=False)
    (chain,) = (c for c in op.chains if c.grid.blocks == meta["blocks"])
    a = chain.grid
    count = 64 * a.n * steps
    measure = partial(budgets, op, [(chain, 0)])

    @jax.jit
    def run(state, dt):
        final, trace = op.advance(state, dt, count, measure=measure)
        return jnp.concatenate((trace[:, 0], measure(final)))

    rows = []
    for speed, polarization, _, _ in ot.packet_waves(meta)[::2]:
        duration = a.blocks / speed
        dt = duration / count
        for seeded in (False, True):
            values = []
            for sign, nodes in ((1, a.x), (-1, a.y)):
                profile = ot.packet(nodes / ns - 0.5)
                if seeded:
                    profile *= np.exp(1j * np.pi * (nodes - 0.5))
                v = (polarization + sign * polarization[:, ::-1])[:, op.nv // 2 :] / 2
                values.append((profile[:, None] * v.ravel())[None])
            pairs = [
                values
                if c is chain
                else [
                    np.zeros((len(c.iys), len(w), np.prod(c.shape)), complex)
                    for w in (c.grid.wc, c.grid.wf)
                ]
                for c in op.chains
            ]
            log = np.asarray(run(op.project(op.assemble(pairs)), dt))
            result = summary(chain, log, dt, duration)
            exact = ot.packet_energy(a.blocks, np.linspace(0, a.blocks, len(log)))
            rows.append(
                {
                    "case": "CB5",
                    "c": speed,
                    "seeded": seeded,
                    "dt": dt,
                    "volume": 0.0,
                    "faces": result["net_outflow_fraction"],
                    "remaining": result["residual_energy_fraction"],
                    "defect": result["energy_balance_defect"],
                    "energy_error": np.max(abs(log[:, 0] / log[0, 0] - exact)),
                }
            )
    return a.check(), rows


def constant_transfer(n, electromagnetic):
    """Check both parities against the local slab bracket including physical ends."""
    g, p = coupling.kinetic_slab(6, 3, ns=n, width=2, ny=2, electromagnetic=electromagnetic)
    g = quadrature(g)
    links = g["ixplus"].at[:, 1].set(-1)
    sbp_slab.relink(g, links, links)
    op = Reference(g, p, spatial_damping=0.0, velocity_damping=0.0, constrain_origin=False)
    rng = np.random.default_rng(42)
    raw = []
    for shape, grid in zip(op.shapes, op.grids, strict=True):
        size = (*shape[:-3], 1, *shape[-2:])
        x = rng.normal(size=size) + 1j * rng.normal(size=size)
        x[..., 0] += x[..., ::-1, 0].conj()
        raw.append(x * grid.fm)
    state = op.project(raw)
    h, (chi, flutter) = op.lift(state)
    rate = op.project(op.bracket.form(state, h))
    x = pack(state, op.nv)
    local = bracket(
        x,
        jnp.zeros(x.shape[-3:], x.dtype),
        jnp.ones_like(x),
        chi + unfold(flutter[..., 1:, :, :], -1, op.nv),
        op.c.pre,
        mixed_precision=False,
    )
    expected = unpack(local)
    return {
        label: float(np.max(abs(a - b)) / np.max(abs(b)))
        for label, a, b in zip(("centre", "face"), rate, expected, strict=True)
    }


def checker(n, me, k, parts, steps=1, nvpar=32, nmu=64, *, velocity_damping):
    exp = Checkerboards(n, velocity_damping)
    args = (exp, "curvature", 0.0)
    rows = []
    checks = {"gradient rank": exp.chain.spurious.shape[1] == 0}
    if "CB1" in parts and n % 2 == 0:
        rows.append(cb.driven(n, "curvature", 0.0, step_factor=2 * steps, experiment=exp))
    if "slab" in parts:
        for b in (1, 2):
            rows.extend(periodic_waves(n, b))
        res, packets = open_waves(n, steps)
        rows.extend(packets)
        checks["open SBP"] = (
            res["balance"] < 1e-11
            and res["moments"] < 1e-11
            and res["rank"] == 2 * n - 1
            and res["divergence_rank"] == 2 * n
        )
    if "CB6" in parts:
        rows.append(kc.separation(*args, k, me))
    if "CB7" in parts:
        rows.extend(kc.dispersion(*args, me, nvpar, nmu))
    if "CB8" in parts:
        rows.extend(kc.transfer(*args))
    if "CB9" in parts:
        rows.extend(kc.connection(*args, k, me, 1.0))
    # the two-velocity slab has no loss windows
    for row in (r for r in rows if r["case"] == "CB1"):
        verdict = cb.assess([row], velocity_damping)
        # the alternating profile streams here instead of copying the constant one
        verdict.pop("undamped identity", None)
        checks.update(verdict)
        row["predicted"] = carrier_gains(row, velocity_damping)
        for key, value in row["predicted"].items():
            checks["carrier " + key] = abs(row[key] / value - 1) < 1e-10
    checks.update(cb.assess([r for r in rows if r["case"] != "CB1"], 0.0))
    result = {"ns": n, "kinetic": {"me": me, "k": k}, "checks": checks, "rows": rows}
    if "CB8" in parts:
        ends = {name: constant_transfer(n, em) for name, em in (("ES", False), ("EM", True))}
        result["constant_transfer"] = ends
        for name, errors in ends.items():
            for grid, error in errors.items():
                checks[f"CB8 constant {name} {grid}"] = error < 1e-10
    return result
