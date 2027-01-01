"""Nodal field response and the constrained Fourier origin."""

import jax.numpy as jnp

from gyaradax.operators.poisson import parallel_moment, phi_from_moment


class Origin:
    """Charge and current constraints on the nonnegative velocity grid."""

    def __init__(self, op):
        self.op = op
        self.volume = 1 / (op.g["bn"] * abs(op.g["ffun"]))[:, None, None]
        if op.p.nlbpar:
            self.r = op.c.fm * 2 * op.g["mugr"][:, None, None, None]
            self.b = op.p.beta / (2 * self.volume)
            self.pressure = op.c.mass * self.r
            self.factor = -self.b / (1 + self.b * jnp.sum(self.pressure * self.r, axis=(0, 1, 2)))

    def compression(self, x):
        return self.factor * jnp.sum(self.pressure * x, axis=(0, 1, 2))

    def apply(self, state, *, project):
        """Apply the physical zero-plane response or its metric projection."""
        e, o = state
        op = self.op
        c, f, p = op.c, op.f, op.p
        x, y = e[op.ix], o[op.ix]

        def total(v):
            return jnp.sum(v, axis=tuple(range(v.ndim - 3)))

        volume = self.volume
        present = op.present[op.ix]
        q = c.mass * c.fz * present
        rho = total(q * x)
        if p.adiabatic_electrons:
            if project:
                x -= present * c.fz * jnp.sum(rho) / jnp.sum(q * c.fz)
            else:
                te = p.tmp_e if p.tmp_e is not None else p.tmp
                ne = p.de_e if p.de_e is not None else p.signz * p.de
                x += (
                    present
                    * c.fz
                    * (te / ne)
                    * (rho / volume - jnp.sum(rho) / jnp.sum(present * volume))
                )
        elif project:
            lift = c.fz
            if p.nlbpar:
                lift = lift + self.b * self.r * total(q * self.r)
            x -= lift * rho / jnp.where(present, total(q * lift), 1)
            j = -f.mass * f.fz * f.pre.species.upar
            current = total(j * y)
            sigma = total(j * j / f.mass)
            mean = 0 if p.nlapar else jnp.sum((current / sigma)[1:]) / jnp.sum((1 / sigma)[1:])
            y -= j / f.mass * (current - mean) / sigma
        elif p.nlbpar:
            x += self.r * self.compression(x)
        return e.at[op.ix].set(x), o.at[op.ix].set(y)


def response(op, e, o):
    """Use the production even field solve at centres and Ampère response on faces."""
    pre = op.c.pre
    fields = pre.fields
    q = parallel_moment(e, fields.field_vp)
    phi = phi_from_moment(q, e, op.p, pre)
    chi = pre.species.bessel * phi
    bpar = apar = None
    if op.p.nlbpar:
        bpar = -jnp.sum(fields.bpar_mu_weight * q, axis=(0, 1, 2)) / fields.phi_diag
        chi += fields.bpar_chi_factor * bpar
    flutter = 0.0
    if op.p.nlapar:
        odd = op.f.pre.fields
        current = parallel_moment(
            o[None] if o.ndim == 5 else o,
            odd.apar_v_weight * odd.apar_gyro_weight,
            axis=(0, 1, 2),
        )[0, 0, 0]
        apar = current / odd.apar_diag
        flutter = odd.apar_chi_vfac * op.f.pre.species.bessel * apar
    return (phi, apar, bpar), chi, flutter
