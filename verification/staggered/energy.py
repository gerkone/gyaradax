"""Parity-restricted field metrics, characteristic ends and transported volume loss."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg as la

from gyaradax.operators.poisson import ADIABATIC_SURFACE_FLOOR
from gyaradax.operators.sbp_parallel import _field_diagonal, _mode_response, _zolotarev_inv_sqrt

BATCH_VALUES = 2**20


def adj(a):
    return a.conj().swapaxes(-1, -2)


def sym(a):
    return (a + adj(a)) / 2


def invariants(j, u, energy, mass_over_temperature):
    """Represent density, common physical flow and energy as perturbations of h/F."""
    masses = np.atleast_1d(mass_over_temperature)
    j = np.broadcast_to(j, (len(masses), *j.shape[1:]))
    density = np.eye(len(masses))[:, None, None, :]
    velocity = (np.sqrt(masses)[:, None, None] * u)[..., None]
    temperature = (energy - 1.5)[..., None]
    return (
        j[..., None]
        * np.concatenate(
            [np.broadcast_to(z, (*j.shape, z.shape[-1])) for z in [density, velocity, temperature]],
            axis=-1,
        )
    ).reshape(-1, len(masses) + 2)


def samples(grid, p):
    """Build the moment columns in the physical kinetic metric on each cell."""
    nv, nm, n = grid.mass.shape[-5:-2]
    u = (np.arange(nv) + 0.5 - nv / 2) * float(grid.pre.grid.dvp)
    j = np.sqrt(np.asarray(grid.weight)).reshape(-1, nv, nm, n)
    energy = -np.log(np.asarray(grid.fm).reshape(-1, nv, nm, n) * np.pi**1.5)
    mt = np.asarray(p.mas) / np.asarray(p.tmp)
    return np.stack([invariants(j[..., i], u[:, None], energy[..., i], mt) for i in range(n)])


def generalized(b, m):
    """Return the largest absolute eigenvalue of each symmetric pencil."""
    root = np.linalg.cholesky(sym(m))
    half = np.linalg.solve(root, sym(b))
    return abs(np.linalg.eigvalsh(sym(np.linalg.solve(root, adj(half))))).max(axis=-1)


def check_rotation(g, p):
    """Require the equilibrium tensors for every requested flow term."""
    shear = np.any(np.asarray(p.uprim))
    if (shear or np.any(np.asarray(p.vcor))) and g.get("hfun") is None:
        raise ValueError("the flow terms require hfun")
    if shear and (g.get("bt_frac") is None or g.get("rfun") is None):
        raise ValueError("flow shear requires bt_frac and rfun")


class Parity:
    """Isometry between one velocity parity and its independent nodes."""

    def __init__(self, shape, sign):
        index = np.arange(np.prod(shape))
        rev = np.flip(index.reshape(shape), axis=-2).ravel()
        self.left = index[index <= rev] if sign > 0 else index[index < rev]
        self.right = rev[self.left]
        self.sign = sign
        self.scale = np.where(self.left == self.right, 0.5, 1 / np.sqrt(2))
        self.index = np.zeros_like(index)
        self.index[self.left] = self.index[self.right] = np.arange(len(self.left))
        self.lift = np.zeros(len(index))
        self.lift[self.left] = self.scale
        self.lift[self.right] += sign * self.scale

    def fold(self, x):
        return (x[..., self.left, :] + self.sign * x[..., self.right, :]) * self.scale[:, None]

    def unfold(self, x):
        return x[..., self.index, :] * self.lift[:, None]


def parities(shape):
    return Parity(shape, 1), Parity(shape, -1)


class Response:
    """Eigenvectors and positive multipliers of the local field space."""

    def __init__(self, columns, values):
        if not (np.all(np.isfinite(values)) and np.all(values > 0)):
            raise ValueError("the active field metric is not positive")
        self.columns = columns
        self.values = values

    def apply(self, x, power):
        return x + self.columns @ ((self.values**power - 1)[..., None] * (adj(self.columns) @ x))


def decompose(pair, c, r, ampere):
    """Factor the density and pressure response apart from the parallel current."""
    even, odd = pair
    count = c.shape[-1] - int(ampere is not None)
    a = even.fold(c[..., :count])
    b = even.fold(r[..., :count])
    q, z = np.linalg.qr(a, mode="reduced")
    k = np.eye(count) + z @ (adj(b) @ q)
    if np.any(
        np.linalg.norm(k - adj(k), axis=(-1, -2)) > 2.0e-12 * np.linalg.norm(k, axis=(-1, -2))
    ):
        raise ValueError("nonreciprocal even response")
    eig, u = np.linalg.eigh(sym(k))
    e = Response(q @ u, eig)
    current = odd.fold(c[..., count:])
    if ampere is None:
        return e, Response(current, eig[..., :0])
    x = odd.fold(r[..., count:])
    d = np.asarray(ampere)[..., None]
    if not np.allclose((adj(x) @ current)[..., 0], d - 1.0, rtol=3.0e-12, atol=3.0e-12):
        raise ValueError("Inconsistent Ampère skin response")
    return e, Response(current / np.linalg.norm(current, axis=-2, keepdims=True), d)


class Local:
    """Moment samples and field maps of one grid, shared by all perpendicular modes."""

    def __init__(self, grid, p):
        mass = np.asarray(grid.mass)
        self.samples = samples(grid, p)
        n, self.nodes = self.samples.shape[:2]
        v = np.broadcast_to(-np.asarray(grid.pre.species.upar), mass.shape).reshape(-1, n).T
        self.flow = adj(self.samples) @ (v[..., None] * self.samples)
        self.mode = _mode_response(grid.pre, p, mass, np.asarray(grid.fz))
        self.ampere = None
        if p.nlapar:
            fields = grid.pre.fields
            diag = np.asarray(fields.apar_diag)
            ratio = np.asarray(fields.kperp_sq).reshape(diag.shape) / diag
            self.ampere = ratio.reshape(n, *diag.shape[-2:])

    def response(self, ix, iy):
        """Return the local field columns and rows with the mode first."""
        pairs = [self.mode(*k)[-2:] for k in zip(ix, iy, strict=True)]
        return tuple(np.stack(x) for x in zip(*pairs, strict=True))

    def metric(self, c, r, ix, iy, pair):
        """Return the two folded inverse weights and a shared local acoustic speed."""
        ampere = None if self.ampere is None else self.ampere[:, ix, iy].T
        response = decompose(pair, c, r, ampere)
        states = [a.apply(f.fold(self.samples), -0.5) for f, a in zip(pair, response, strict=True)]
        return response, generalized(self.flow, sum(adj(x) @ x for x in states))


def pole_core(columns, values, inverse):
    """Return the symmetric Woodbury core of each shifted inverse, with modes leading."""
    gram = np.einsum("pm,...mi,...mj->...pij", inverse, columns, columns)
    # split signed updates symmetrically without dividing by vanishing coefficients
    scale = np.sqrt(abs(values))
    signs = np.where(values < 0, -1, 1)
    eye = np.eye(columns.shape[-1])
    system = signs[..., None] * eye + scale[..., None] * gram * scale[..., None, :]
    return sym(scale[..., None] * np.linalg.solve(system, eye * scale[..., None, :]))


class Boundary:
    """Apply characteristic loss at one end of many lines with positive rational poles.

    The poles and streaming speeds are common. `modes` holds the field columns and Woodbury
    cores of each parity with the line first.
    """

    def __init__(self, pair, c, r, ampere, velocity, j, sign):
        even, odd = pair
        self.signed = sign * velocity * j**2
        v = (velocity[odd.left] - velocity[odd.right]) / 2
        active = abs(v[v != 0])
        self.forms, self.modes = [], []
        if not len(active):
            return
        e, o = decompose(pair, c, r, ampere)
        # bound the nonzero singular values squared by the metric extrema of all lines
        lo = active.min() ** 2 * e.values.min(initial=1) * o.values.min(initial=1)
        hi = active.max() ** 2 * e.values.max(initial=1) * o.values.max(initial=1)
        sigma, self.weights = _zolotarev_inv_sqrt(lo, hi)
        shifts = sigma[:, None] ** 2
        self.streaming = np.zeros_like(self.signed)
        self.streaming[odd.left] = v * j[odd.left]
        self.streaming[odd.right] = -self.streaming[odd.left]
        for source, target, a, b in ((even, odd, e, o), (odd, even, o, e)):
            speed = (velocity[target.left] - velocity[target.right]) / 2
            inverse = 1 / (speed**2 + shifts)
            moved = speed[:, None] * a.columns[..., source.index[target.left], :]
            columns = np.concatenate((moved, b.columns), axis=-1)
            direct = np.repeat((a.values - 1)[..., None, :], len(shifts), axis=-2)
            values = np.concatenate((direct, shifts * (1 / b.values - 1)[..., None, :]), axis=-1)
            self.forms.append((target, inverse))
            self.modes.append((columns, pole_core(columns, values, inverse)))

    def penalty(self, modes, e, o):
        """Return separate weak corrections and the outgoing energy loss of one line."""
        de, do = self.signed * o, -self.signed * e
        if not self.forms:
            return de / 2, do / 2, 0.0
        corrections = []
        work = 0.0
        for (target, inverse), (columns, core), x in zip(self.forms, modes, (e, o), strict=True):
            z = target.fold((self.streaming * x)[:, None])[:, 0]
            moments = jnp.einsum("pij,pj->pi", core, (inverse * z) @ columns)
            y = self.weights @ (inverse * (z - moments @ columns.T))
            corrections.append(self.streaming * target.unfold(y[:, None])[:, 0])
            work += jnp.vdot(z, y).real
        return (de - corrections[0]) / 2, (do - corrections[1]) / 2, work / 2


def equilibrium(g, grid, p):
    """Return the nonsingular local response at the constrained origin."""
    n = grid.fm.shape[-3]

    def pack(a):
        return np.broadcast_to(a, grid.fm.shape).reshape(-1, n).T

    j = pack(np.sqrt(grid.weight))
    charge = j * pack(grid.fz / grid.fm)
    velocity = pack(-grid.pre.species.upar)
    pressure = j * pack(2 * np.asarray(g["mugr"])[:, None, None, None])
    volume = 1 / (np.asarray(g["bn"]) * abs(np.asarray(g["ffun"])))
    if p.adiabatic_electrons:
        ne = p.de_e if p.de_e is not None else p.signz * p.de
        te = p.tmp_e if p.tmp_e is not None else p.tmp
        vector = charge
        eig = 1 + float(te / ne) * np.sum(charge**2, axis=1) / volume
    else:
        vector = pressure
        beta = float(p.beta) if p.nlbpar else 0.0
        eig = 1 / (1 + beta * np.sum(pressure**2, axis=1) / (2 * volume))
    column = (vector / np.linalg.norm(vector, axis=1, keepdims=True))[..., None]
    response = Response(column, eig[:, None])
    return response, j, charge, velocity


def reference(g, grid, p):
    """Use the nonconstant velocity tangent and the single even field direction."""
    response, _, charge, velocity = equilibrium(g, grid, p)
    column, eig = response.columns, response.values[:, 0]
    states = response.apply(samples(grid, p), -0.5)
    normal = response.apply(np.stack([charge, charge * velocity], axis=-1), -0.5)
    rates = []
    for y, a, v, u, d in zip(states, normal, velocity, column, eig, strict=True):
        if not p.adiabatic_electrons:
            q = la.orth(a)
            y = y - q @ (q.T @ y)
        basis = la.orth(y)
        if not basis.shape[1]:
            raise ValueError("the origin has no admissible collective moment")
        if not p.adiabatic_electrons:
            basis -= q @ (q.T @ basis)
        z = Response(u, np.array([d])).apply(basis, 0.5)
        b = z.T @ (v[:, None] * z)
        rates.append(max(abs(la.eigvalsh((b + b.T) / 2))))
    return np.asarray(rates)


def harmonic(anchor, j, loc):
    """Factor each distinct five-cell harmonic mean in the equilibrium metric."""
    w = np.array([1, 4, 6, 4, 1]) / 16
    d = 1 / np.sqrt(np.einsum("i,rij->rj", w, (1 / j**2)[loc]))
    u = anchor.columns[..., 0]
    b = d[:, :, None] * (np.sqrt(w)[None, :, None] * (u / j)[loc]).transpose(0, 2, 1)
    q, r = np.linalg.qr(b, mode="reduced")
    gram = np.eye(r.shape[1]) + (r * (anchor.values[..., 0][loc] - 1)[:, None, :]) @ r.transpose(
        0, 2, 1
    )
    eig, v = np.linalg.eigh((gram + gram.transpose(0, 2, 1)) / 2)
    if np.min(eig) <= 0:
        raise ValueError("invalid row weights")
    return d, q @ v, 1 / np.sqrt(eig) - 1


def windows(cells, periodic):
    if periodic:
        cells = np.concatenate((cells, cells[:4]))
    return np.lib.stride_tricks.sliding_window_view(cells, 5)


class Turn:
    """Share the mass, velocity envelope and equilibrium factors across modes."""

    def __init__(self, g, grid, p, fold, which):
        self.local = Local(grid, p)
        local, j, _, velocity = equilibrium(g, grid, p)
        self.mass = j[:, fold.left]
        self.anchor = Response(fold.fold(local.columns), local.values)
        nv, nm = grid.mass.shape[-5:-3]
        half = (nv + 1 - which) // 2
        column = fold.fold((j * velocity if which else j)[..., None])
        envelope = column.reshape(len(j), -1, half, nm)
        self.envelope = envelope / np.linalg.norm(envelope, axis=2, keepdims=True)

        # open faces keep both endpoints, closed faces omit the first
        n = len(j) - which
        opened = windows(np.concatenate((np.arange(n), np.arange(len(j)))), False)
        closed = windows(np.arange(which, len(j)), True)
        locations = np.unique(np.vstack((opened, closed)), axis=0)
        self.index = {tuple(row): i for i, row in enumerate(locations)}
        self.diag, self.basis, self.scale = harmonic(self.anchor, self.mass, locations)


def update(x, basis, scale):
    moments = jnp.einsum("nir,ni->nr", basis, x)
    return x + jnp.einsum("nir,nr->ni", basis, scale * moments)


class Modes(NamedTuple):
    """Local speeds and compressed field response, with the line first."""

    speed: np.ndarray
    profiles: np.ndarray | None
    scale: np.ndarray | None
    mean: tuple | None


class Factors(NamedTuple):
    """Transport one line to equilibrium and take weighted fourth differences."""

    turn: Turn
    cells: np.ndarray
    rows: np.ndarray
    periodic: bool
    mode: Modes

    def forward(self, z):
        """Apply the active inverse square root followed by the equilibrium square root."""
        t, k = self.turn, self.cells
        if self.mode.profiles is None:
            return z
        mass = jnp.asarray(t.mass)[k]
        x = mass * z
        if self.mode.profiles.shape[-1]:
            envelope = jnp.asarray(t.envelope)[k]
            moments = jnp.einsum("nsvm,nsvm->nsm", envelope, x.reshape(envelope.shape))
            weights = jnp.einsum("nsmr,nsm->nr", self.mode.profiles, moments) * self.mode.scale
            mu = jnp.einsum("nsmr,nr->nsm", self.mode.profiles, weights)
            x += (envelope * mu[:, :, None, :]).reshape(x.shape)
        anchor = t.anchor
        local = (
            update(x, jnp.asarray(anchor.columns)[k], jnp.asarray(np.sqrt(anchor.values) - 1)[k])
            / mass
        )
        if self.mode.mean is not None:
            left, right = self.mode.mean
            local += left * jnp.sum(right * z)
        return local

    def root(self, z):
        """Weight each complete fourth difference by its harmonic square root."""
        x = self.forward(z)
        if self.periodic:
            x = jnp.concatenate((x, x[:4]))
        diff = jnp.diff(x, n=4, axis=0) / 16
        t, r = self.turn, self.rows
        y = self.mode.speed * jnp.asarray(t.diag)[r] * diff
        return update(y, jnp.asarray(t.basis)[r], jnp.asarray(t.scale)[r])

    def form(self, z):
        y = self.root(z)
        return jax.linear_transpose(self.root, z)(y)[0], jnp.vdot(y, y).real


def mean_factors(grid, p, fold, ix, iy, c, r, active, turn):
    """Factor the zonal density response in the local energy representation."""
    f = grid.pre.fields

    def local(x):
        x = np.asarray(x)[..., ix, iy]
        return x.reshape(-1, len(ix)).T[..., None]

    diag, corr = local(_field_diagonal(grid.pre, p)), local(f.phi_corr_weight)
    total = f.phi_tmp_e / f.phi_de_e - jnp.sum(f.phi_corr_weight, axis=2, keepdims=True)
    delta = local(total)[:, :1]
    if not np.all(np.isfinite(delta)) or np.any(delta < ADIABATIC_SURFACE_FLOOR):
        raise ValueError("the zonal surface solve is unresolved")
    col = fold.fold(c)[..., 0] / diag
    row = fold.fold(r)[..., 0] * diag * corr / delta
    b = active.apply(col[..., None], -0.5)
    d = active.apply(row[..., None], -0.5)
    norm = np.sqrt(1 + np.sum(b * d, axis=(1, 2, 3)))[:, None, None]
    left = -turn.anchor.apply(b, 0.5)[..., 0] / (turn.mass * norm)
    right = turn.mass * active.apply(d, -0.5)[..., 0] / (1 + norm)
    return left, right


def coefficients(g, grid, p, chain, which, turn):
    """Compress the active response of each line onto the shared velocity envelope."""
    fold = chain.pair[which]
    periodic = chain.grid.closed
    select = chain.rows[which]
    cells = chain.index[which][0]
    rows = np.array([turn.index[tuple(row)] for row in windows(cells, periodic)])
    centre = select[(np.arange(len(rows)) + 2) % len(cells)]
    lines, blocks = chain.paths.shape
    ix, iy = chain.paths.ravel(), np.repeat(chain.iys, blocks)
    # a group shares its binormal multiplicity and never mixes in the constrained plane
    zonal = g["krho"][iy[0]] == 0
    if zonal and g["kxrh"][ix[0]] == 0:
        if len(ix) != 1 or not periodic:
            raise ValueError("the constrained plane is a closed singleton")
        speed = np.sqrt(reference(g, grid, p)[centre, None])
        return Factors(turn, cells, rows, periodic, Modes(speed[None], None, None, None))
    zonal = zonal and not which and p.adiabatic_electrons
    if zonal and (blocks != 1 or not periodic):
        raise ValueError("a zonal surface needs a closed turn")

    def batch(ix, iy):
        c, r = turn.local.response(ix, iy)
        pair, speed = turn.local.metric(c, r, ix, iy, chain.pair)
        active = pair[which]
        columns = active.columns.reshape(len(ix), *turn.envelope.shape, -1)
        profiles = np.einsum("nsvm,knsvmr->knsmr", turn.envelope, columns)
        mean = mean_factors(grid, p, fold, ix, iy, c, r, active, turn) if zonal else None
        return Modes(np.sqrt(speed), profiles, 1 / np.sqrt(active.values) - 1, mean)

    # bound the working memory of the full velocity columns
    step = max(1, BATCH_VALUES // (turn.local.nodes * len(turn.mass)))
    parts = [batch(ix[i : i + step], iy[i : i + step]) for i in range(0, len(ix), step)]
    modes = jax.tree.map(lambda *x: np.concatenate(x), *parts)

    def join(x, nodes):
        return x.reshape(lines, blocks * x.shape[1], *x.shape[2:])[:, nodes]

    speed = join(modes.speed, centre)[..., None]
    profiles, scale = (join(x, select) for x in (modes.profiles, modes.scale))
    return Factors(turn, cells, rows, periodic, Modes(speed, profiles, scale, modes.mean))
