"""Staggered checkerboards on periodic and open field lines.

Each case is a generator of rows with an observable, its reference and the measured value.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends.jax.spectral import bracket
from verification import checkerboard as cb
from verification import coupling, orbit_run, sbp_slab, wave_theory
from verification import kinetic_checkerboard as kc
from verification import orbit_theory as ot
from verification.checkerboard import observed
from verification.checkerboard_theory import Polarizations
from verification.staggered import Nodal

from ..core.velocity import quadrature, unfold
from .adapter import PeriodicDiagnostics, pack, unpack
from .packets import PacketBudget
from .parallel import response


def carrier_gains(row, closure, spatial):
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
    rate = ref.generator(n // 2) + closure * ref.loss(n // 2)
    if spatial:
        rate += spatial * ref.spatial_loss(n, n // 2)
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


def carrier(operator, ns, nvpar, nmu, step_factor):
    """Compare the evolved alternating CB1 launch with the exact finite velocity generator."""
    row = cb.driven(operator, ns, nvpar=nvpar, nmu=nmu, step_factor=step_factor)
    for key, value in carrier_gains(row, operator.closure, operator.spatial).items():
        yield observed(key, row[key] / value, 1.0)


def _periodic(operator, ns, blocks):
    """Measure the four waves on every cell of a uniform chain, without damping."""
    chain = PeriodicDiagnostics(ns, blocks)
    n = chain.size
    waves = Polarizations(operator.mu_factors(4))
    g, p = sbp_slab.slab(n, kx=0.3, mass_ratio=0.04)
    g = quadrature(g)
    g["ffun"] = g["ffun"] / blocks
    op = operator.undamped.solver(g, p)
    basis = jnp.asarray(waves.g.reshape(2, 2, 4, 4))

    def probe(index):
        x = (
            jnp.zeros((2, 2, 4, n, 3, 1), complex)
            .at[..., index % n, 2, 0]
            .set(basis[..., index // n])
        )
        state = unpack(x)
        phi, apar, _ = op.fields(state)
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
    even = np.kron(np.eye(2), np.ones((2, 2)) / 2)
    odd = np.eye(4) - even
    ref = -np.kron(np.diag(waves.c) @ even, chain.q) + np.kron(np.diag(waves.c) @ odd, chain.q.T)
    errors = {
        "imaginary": np.max(abs(gen.imag)) / ns,
        "field": np.max(abs(field - expected) / (1 + abs(expected))),
        "span": np.max(abs(data - waves.g @ coeff) / (ns + abs(data))),
        "leakage": np.max(leak) / ns,
        "central_rate": np.max(abs(gen / ns - ref)),
        "energy_balance": np.max(abs(gen + gen.conj().T)) / ns,
    }
    theta = 2 * np.pi * np.arange(n // 2 + 1) / n
    phase = np.exp(1j * theta[:, None] * np.arange(n))
    symbol, decay, transit, high, opposite, gain = [], [], [], [], [0.0], [0.0]
    for i, c in enumerate(waves.c):
        lifted = (even[:, i] + np.exp(0.5j * theta[:, None]) * odd[:, i])[:, :, None] * phase[
            :, None, :
        ]
        rate = (lifted.reshape(-1, 4 * n) @ gen.T).reshape(lifted.shape)
        symbol.append(
            np.max(abs(rate + 1j * c * ns * theta[:, None, None] * lifted)) / (abs(c) * ns)
        )
        decay.append(
            np.max(abs(np.sum((rate * lifted.conj()).real, axis=(1, 2)))) / (abs(c) * n * ns)
        )
        for k in [1, n // 2] if blocks == 1 else [1]:
            b = phase[k]
            matrix = np.einsum("a,iajb,b->ij", b.conj(), gen.reshape(4, n, 4, n), b) / n
            rot = even + np.exp(0.5j * theta[k]) * odd
            duration = (blocks if k == 1 else 10 / ns) / abs(c)
            times = np.linspace(0, duration, 17 if k == 1 else 41)
            path = kc._trace(rot.conj().T @ matrix @ rot, np.eye(4)[i], times)
            if k == 1:
                transit.append(np.linalg.norm(path[-1] - np.eye(4)[i]))
                high.append(chain.diagnostics(path[-1, :, None] * b)["high"])
            else:
                energy = abs(path) ** 2
                opposite.append(np.sqrt(np.delete(energy, i, axis=1).sum(axis=1).max()))
                gain.append(np.sqrt(energy.sum(axis=1).max()) - 1)
    errors.update(
        symbol=np.max(symbol),
        projected_damping=np.max(decay),
        transit_error=np.max(transit),
        upper_band_fraction=np.max(high),
        opposite_waves=np.max(opposite),
        energy_growth=np.maximum(0.0, np.max(gain)),
    )
    return errors


def waves(operator, ns):
    """Probe every wave on one periodic block and on a linked pair, as CB2 to CB4."""
    single, linked = (_periodic(operator, ns, blocks) for blocks in (1, 2))
    for name, error in single.items():
        yield observed(name, np.maximum(error, linked[name]))


def packets(operator, ns, steps):
    """Account for the energy of electromagnetic packets that leave an open pair, as CB5."""
    operator = operator.undamped
    meta = orbit_run.configuration("P4", ns=ns)
    meta.update(operator.labels(ns, meta["nmu"]))
    g, p, _ = orbit_run.setup(meta, operator)
    op = operator.solver(g, p)
    (chain,) = (c for c in op.chains if c.grid.blocks == meta["blocks"])
    a = chain.grid
    count = steps * a.n
    budget = PacketBudget(op, direction=1)

    @jax.jit
    def run(state, dt):
        final, trace = budget.advance(state, dt, count)
        last = budget.measure(final, op.stage(final))
        return jnp.concatenate((trace, last[None]))

    rows = {False: [], True: []}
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
                values.append((v.ravel()[:, None] * profile)[:, None])
            pairs = [
                values
                if c is chain
                else [
                    np.zeros((np.prod(c.shape), len(c.iys), len(w)), complex)
                    for w in (c.grid.wc, c.grid.wf)
                ]
                for c in op.chains
            ]
            log = np.asarray(run(op.project(op.assemble(pairs)), dt))
            result = ot.packet_balance(log, dt)
            exact = ot.packet_energy(a.blocks, np.linspace(0, a.blocks, len(log)))
            result["packet_energy"] = np.max(abs(log[:, 0] / log[0, 0] - exact))
            rows[seeded].append(result)
    check = a.check()
    yield observed("summation_by_parts", check["balance"])
    yield observed("moments", check["moments"])
    yield observed("gradient_rank", check["rank"], len(a.x) - 1)
    yield observed("divergence_rank", check["divergence_rank"], a.n)

    def largest(key, group):
        return np.max([abs(r[key]) for r in group])

    both = rows[False] + rows[True]
    yield observed("energy_rate", largest("max_work_defect", both))
    yield observed("energy_budget", largest("energy_balance_defect", both))
    yield observed("interior_budget", largest("interior_balance_defect", both))
    yield observed("packet_energy", largest("packet_energy", rows[False]))
    yield observed("carrier_remaining", largest("residual_energy_fraction", rows[True]))


def _transfer(n, electromagnetic):
    """Check both parities against the local slab bracket including physical ends."""
    g, p = coupling.kinetic_slab(6, 3, ns=n, width=2, ny=2, electromagnetic=electromagnetic)
    g = quadrature(g)
    links = g["ixplus"].at[:, 1].set(-1)
    sbp_slab.relink(g, links, links)
    op = Nodal(g, p, closure=0.0, constrain_origin=False)
    rng = np.random.default_rng(42)
    raw = []
    for shape, grid in zip(op.shapes, op.grids, strict=True):
        size = (*shape[:-3], 1, *shape[-2:])
        x = rng.normal(size=size) + 1j * rng.normal(size=size)
        x[..., 0] += x[..., ::-1, 0].conj()
        raw.append(x * grid.fm)
    state = op.project(raw)
    chi, flutter = field = op.lift(state)[1]
    rate = op.project(op.bracket(state, field))
    flutter = jnp.broadcast_to(flutter, state[1].shape)
    x = pack((state[0][..., op.cells, :, :], state[1]), op.nv)
    local = bracket(
        x,
        jnp.zeros(x.shape[-3:], x.dtype),
        jnp.ones_like(x),
        chi[..., op.cells, :, :] + unfold(flutter[..., 1:, :, :], -1, op.nv),
        replace(
            op.c.pre, spectral=replace(op.c.pre.spectral, dum_s=op.c.pre.spectral.dum_s[op.cells])
        ),
        mixed_precision=False,
    )
    even, odd = unpack(local)
    expected = (
        jnp.pad(even, [(0, 0)] * (even.ndim - 3) + [(1, 1), (0, 0), (0, 0)], mode="edge")
        * op.present,
        odd,
    )
    for label, a, b in zip(("centre", "face"), rate, expected, strict=True):
        yield label, np.max(abs(a - b)) / np.max(abs(b))

    if not electromagnetic:
        # only zonal and nonzonal pairs contribute to ky index one
        def endpoint(e):
            pair = e, jnp.zeros_like(state[1])
            return op.bracket(pair, op.lift(pair)[1])[0][..., 0, :, 1]

        z = jnp.sin(2 * jnp.pi * (jnp.arange(n) + 0.5) / n) / (2 * jnp.pi)
        e = state[0].at[..., op.cells, :, 0].multiply(z[:, None])
        yield "mixed_endpoint", np.linalg.norm(endpoint(e)) / np.linalg.norm(endpoint(state[0]))


def transfer(operator, ns):
    """Compare constant slab products and a smooth zonal leg at a mixed end."""
    for name, electromagnetic in (("electrostatic", False), ("electromagnetic", True)):
        for grid, error in _transfer(ns, electromagnetic):
            yield observed(f"{name}_{grid}", error)
