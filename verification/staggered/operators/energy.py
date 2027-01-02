"""Field metrics of both parities and characteristic ends."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from gyaradax.operators.sbp_parallel import _mode_response, _zolotarev_inv_sqrt


def adj(a):
    return a.conj().swapaxes(-1, -2)


def sym(a):
    return (a + adj(a)) / 2


class Response:
    """Eigenvectors and positive multipliers of the local field space."""

    def __init__(self, columns, values):
        if not (np.all(np.isfinite(values)) and np.all(values > 0)):
            raise ValueError("the active field metric is not positive")
        self.columns = columns
        self.values = values

    def apply(self, x, power):
        return x + self.columns @ ((self.values**power - 1)[..., None] * (adj(self.columns) @ x))


def _even_metric(columns, rows, *, centres=None):
    """Restrict the whitened field metric to the charge and pressure span."""
    q, z = np.linalg.qr(columns, mode="reduced")
    k = np.eye(q.shape[-1]) + z @ (adj(rows) @ q)
    defect = np.linalg.norm(k - adj(k), axis=(-1, -2))
    bad = defect > 2.0e-12 * np.linalg.norm(k, axis=(-1, -2))
    if np.any(bad):
        message = "nonreciprocal even response"
        if centres is not None:
            ix, iy, cells = centres
            s = np.flatnonzero(cells)[np.argmax(bad)]
            message += f" at ix={ix}, iy={iy}, s={s}"
        raise ValueError(message)
    return q, sym(k)


def decompose(c, r, ampere):
    """Factor the density and pressure response apart from the parallel current."""
    count = c.shape[-1] - int(ampere is not None)
    current, x = c[..., count:], r[..., count:]
    q, k = _even_metric(c[..., :count], r[..., :count])
    eig, u = np.linalg.eigh(k)
    e = Response(q @ u, eig)
    if ampere is None:
        return e, Response(current, eig[..., :0])
    d = np.asarray(ampere)[..., None]
    if not np.allclose((adj(x) @ current)[..., 0], d - 1.0, rtol=3.0e-12, atol=3.0e-12):
        raise ValueError("Inconsistent Ampère skin response")
    return e, Response(current / np.linalg.norm(current, axis=-2, keepdims=True), d)


def _even_maps(grid, p):
    # half of the velocities cannot cancel products of opposite parity
    return _mode_response(
        grid.pre, replace(p, nlapar=False), np.asarray(grid.mass), np.asarray(grid.fz)
    )


def check_metric(op):
    """Check the physical centre and face responses independently of numerical loss."""

    def check(values, mask, grid):
        bad = mask & (~np.isfinite(values) | (values <= 0))
        if bad.any():
            s, ix, iy = np.argwhere(bad)[0]
            raise ValueError(
                f"Invalid {grid} field metric at ix={ix}, iy={iy}, s={s}, "
                f"minimum eigenvalue={values[s, ix, iy]:.8g}"
            )

    if op.p.nlapar:
        f = op.f.pre.fields
        diag = np.asarray(f.apar_diag)
        check(np.asarray(f.kperp_sq).reshape(diag.shape) / diag, op.active, "face")
    if op.p.nlbpar:
        even = _even_maps(op.c, op.p)
        minimum = np.ones(op.present.shape)
        for ix, iy in np.argwhere(op.active):
            cells = op.present[:, ix, iy]
            c, r = even(ix, iy)[-2:]
            _, k = _even_metric(c[cells], r[cells], centres=(ix, iy, cells))
            minimum[cells, ix, iy] = np.linalg.eigvalsh(k)[:, 0]
        check(minimum, op.present & op.active, "centre")


class FieldMaps:
    """Mass-weighted field columns and rows of one grid, with the odd current last."""

    def __init__(self, grid, p):
        self.even = _even_maps(grid, p)
        self.odd = None
        if p.nlapar:
            f = grid.pre.fields
            diag = np.asarray(f.apar_diag)
            root = np.sqrt(np.asarray(grid.mass))
            row = np.asarray(f.apar_v_weight) * np.asarray(f.apar_gyro_weight) / diag / root
            ratio = np.asarray(f.kperp_sq).reshape(diag.shape) / diag
            self.odd = [
                x.reshape(-1, *diag.shape[-3:])
                for x in (np.asarray(f.g2f_factor) * root, row, ratio)
            ]

    def __call__(self, ix, iy):
        """Return columns, rows and the Ampère ratio with the mode and the cell first."""
        pairs = [self.even(*k)[-2:] for k in zip(ix, iy, strict=True)]
        c, r = (np.stack(x) for x in zip(*pairs, strict=True))
        if self.odd is None:
            return c, r, None
        column, row, ratio = (x[..., ix, iy].T for x in self.odd)
        c, r = (np.concatenate((a, b[..., None]), -1) for a, b in ((c, column), (r, row)))
        return c, r, ratio[..., 0]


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
    """Apply characteristic loss at one end of all open lines with positive rational poles.

    The poles and streaming speeds are common. `modes` holds the field columns and Woodbury
    cores of each parity with the line first.
    """

    def __init__(self, c, r, ampere, velocity, j, sign):
        self.signed = sign * velocity * j**2
        self.streaming = velocity * j
        active = abs(velocity[velocity != 0])
        self.modes = []
        if not len(active):
            return
        e, o = decompose(c, r, ampere)
        # bound the nonzero singular values squared by the metric extrema of all lines
        lo = active.min() ** 2 * e.values.min(initial=1) * o.values.min(initial=1)
        hi = active.max() ** 2 * e.values.max(initial=1) * o.values.max(initial=1)
        sigma, self.weights = _zolotarev_inv_sqrt(lo, hi)
        shifts = sigma[:, None] ** 2
        self.inverse = 1 / (velocity**2 + shifts)
        for a, b in ((e, o), (o, e)):
            columns = np.concatenate((velocity[:, None] * a.columns, b.columns), axis=-1)
            direct = np.repeat((a.values - 1)[..., None, :], len(shifts), axis=-2)
            values = np.concatenate((direct, shifts * (1 / b.values - 1)[..., None, :]), axis=-1)
            self.modes.append((columns, pole_core(columns, values, self.inverse)))

    def penalty(self, e, o):
        """Return separate weak corrections and the outgoing energy loss of each line."""
        signed, streaming = self.signed[:, None], self.streaming[:, None]
        de, do = signed * o, -signed * e
        if not self.modes:
            return de / 2, do / 2, jnp.zeros(e.shape[-1])
        corrections = []
        work = 0.0
        for (columns, core), x in zip(self.modes, (e, o), strict=True):
            z = streaming * x
            moments = jnp.einsum("lpij,pm,ml,lmj->lpi", core, self.inverse, z, columns)
            y = jnp.einsum("p,pm,ml->ml", self.weights, self.inverse, z)
            y -= jnp.einsum("p,pm,lpi,lmi->ml", self.weights, self.inverse, moments, columns)
            corrections.append(streaming * y)
            work += (z.conj() * y).real.sum(axis=0)
        return (de - corrections[0]) / 2, (do - corrections[1]) / 2, work / 2


class Ends:
    """Characteristic loss at both ends of all open lines, evaluated together."""

    def __init__(self, op):
        self.indices = [i for i, c in enumerate(op.chains) if not c.grid.closed]
        self.lines = [op.chains[i] for i in self.indices]
        self.sides = []
        if not self.lines:
            return
        maps = FieldMaps(op.f, op.p)
        iys = np.concatenate([c.iys for c in self.lines])
        first = self.lines[0]
        v, j = (
            first.local(x, 1)[:, 0]
            for x in (-op.f.pre.species.upar, np.sqrt(np.asarray(op.f.weight)))
        )
        for k, sign in ((0, 1), (-1, -1)):
            turns = np.concatenate([c.paths[:, k] for c in self.lines])
            columns, rows, ratio = maps(turns, iys)
            skin = None if ratio is None else ratio[:, k]
            self.sides.append(Boundary(columns[:, k], rows[:, k], skin, v[:, k], j[:, k], sign))

    def __call__(self, states, rates):
        """Add the end corrections to the weak rates and return the outward flux of each line."""
        loss = [jnp.zeros(e.shape[1]) for e, _ in rates]
        if not self.sides:
            return rates, loss
        chosen = self.indices
        traces = [c.grid.traces(*states[i]) for c, i in zip(self.lines, chosen, strict=True)]
        cuts = np.cumsum([len(c.iys) for c in self.lines])[:-1]
        rates = list(rates)
        for k, (end, pairs) in enumerate(zip(self.sides, zip(*traces, strict=True), strict=True)):
            even, odd = (jnp.concatenate(x, axis=-1) for x in zip(*pairs, strict=True))
            de, do, power = end.penalty(even, odd)
            split = [jnp.split(x, cuts, axis=-1) for x in (de, do, power)]
            for i, a, b, w in zip(chosen, *split, strict=True):
                e, o = rates[i]
                rates[i] = e.at[..., -k].add(a), o.at[..., -k].add(b)
                loss[i] += w
        return rates, loss
