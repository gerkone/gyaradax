"""Conservative perpendicular bracket for nodal distributions."""

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends.jax.spectral import _nl_v_chunks, _pack_full_z2z, _z2z_inputs

from ..core.interpolation import centre_to_face


class Products:
    """Weak perpendicular products on the planes of one grid.

    Modes with different end weights interact through a symmetric form of all three legs. It needs
    the open and the linked part of each leg separately on the four planes next to a mixed end.
    """

    def __init__(self, op, which, inputs):
        self.pre = op.c.pre
        self.join = op.join if which == 0 and not op.present.all() else None
        self.present = op.present
        self.inputs = inputs
        self.dtype = jnp.complex64 if op.p.mixed_precision else jnp.complex128
        real = np.float32 if op.p.mixed_precision else np.float64
        w = op.weights[which]

        def common(rows, mask):
            values = w[rows][:, mask]
            if not np.allclose(values, values[:, :1], rtol=1e-14, atol=0):
                raise ValueError("Expected one weight for each kind of line end")
            return values[:, 0, None, None].astype(real)

        self.ends = []
        lo, hi = 0, len(w)
        for rows, key in ((slice(0, 4), "ixminus"), (slice(-4, None), "ixplus")):
            mask = np.asarray(op.g[key]) < 0
            if mask.any() and not mask.all():
                self.ends.append((rows, mask))
                if rows.start == 0:
                    lo += 4
                else:
                    hi -= 4
        inner = slice(lo, hi)
        self.weight = common(inner, np.ones(w.shape[1:], dtype=bool))
        self.count = len(self.weight) + 8 * len(self.ends)
        if self.ends:
            planes = np.arange(len(w), dtype=np.int32)
            self.rows = np.concatenate(
                [planes[inner], *(np.tile(planes[r], 2) for r, _ in self.ends)]
            )
            self.keep = np.ones((self.count, *w.shape[1:]), dtype=bool)
            for i, (_, mask) in enumerate(self.ends):
                start = len(self.weight) + 8 * i
                self.keep[start : start + 4] = mask
                self.keep[start + 4 : start + 8] = ~mask
            self.mask = np.stack([mask for _, mask in self.ends])[:, None]
            self.opened = np.stack([common(rows, mask) for rows, mask in self.ends])
            self.linked = np.stack([common(rows, ~mask) for rows, mask in self.ends])

    def extend(self, x):
        """Interpolate a linked leg between the two cells adjacent to its shared face."""
        ends = self.join(x[..., [1, -2], :, :])
        ends = jnp.where(self.present[[0, -1]], x[..., [0, -1], :, :], ends)
        return jnp.concatenate((ends[..., :1, :, :], x[..., 1:-1, :, :], ends[..., 1:, :, :]), -3)

    def gradients(self, x, *, potential=False):
        """Return both derivatives as one complex field, with separate parts at mixed ends."""
        spectral = self.pre.spectral
        x = x.astype(self.dtype)
        if self.join is not None:
            x = self.extend(x)
        if self.ends:
            x = jnp.where(self.keep, x[..., self.rows, :, :], 0)
        packed = _pack_full_z2z(
            x,
            *self.inputs,
            spectral.mrad,
            spectral.mphi,
            spectral.mphiw3,
            x.shape[-1],
            self.dtype,
        )
        # normalize only the state inverse so the product needs no forward scaling
        return jnp.fft.ifft2(packed, norm="forward" if potential else "backward")

    def __call__(self, *terms):
        """Sum the products of (state gradients, potential gradients, potential factor)."""
        spectral = self.pre.spectral
        size = spectral.mrad, spectral.mphi
        nky = self.pre.grid.ky_b.size
        m = len(self.weight)

        def product(a, b):
            return b.real * a.imag - b.imag * a.real

        def mean(a):
            return a.mean(axis=-3, keepdims=True)

        def sides(x):
            return x[..., m:, :, :].reshape(*x.shape[:-3], len(self.ends), 2, 4, *size)

        def split(x):
            return x[..., 0, :, :, :], x[..., 1, :, :, :]

        results = []
        if m:
            real = sum(f * product(a[..., :m, :, :], b[..., :m, :, :]) for a, b, f in terms)
            half = jnp.fft.rfft2(self.weight * real)
            results.append(half[..., spectral.jind, :nky])
        if self.ends:
            rows = np.asarray(spectral.jind)[:, None]
            cols = np.arange(nky)
            opened, linked = self.opened, self.linked
            real = 0.0
            for a, b, f in terms:
                a, b = sides(a), sides(b)
                ao, al = split(a)
                bo, bl = split(b)
                mao, mal = split(mean(a))
                mbo, mbl = split(mean(b))
                total, change = product(ao + al, bo + bl), opened - linked
                co, cl = split(mean(change[:, None] * product(a, b)))
                to_open = opened * total - cl
                to_open -= change * (product(al - mal, bo) + product(ao, bl - mbl))
                to_linked = linked * total + co
                to_linked += change * (product(ao - mao, bl) + product(al, bo - mbo))
                real += f[..., None] * jax.lax.complex(to_open, to_linked)
            # one transform returns the two real fields as its Hermitian parts
            full = jnp.fft.fft2(real)
            here, there = full[..., rows, cols], full[..., -rows % size[0], -cols % size[1]].conj()
            ends = jnp.where(self.mask, (here + there) / 2, (here - there) * -0.5j)
            for i, (side, _) in enumerate(self.ends):
                results.insert(0 if side.start == 0 else len(results), ends[..., i, :, :, :])
        grid = self.pre.grid
        result = jnp.concatenate(results, axis=-3).astype(jnp.complex128)
        if self.join is not None:
            result = jax.linear_transpose(self.extend, result)(result)[0]
        return result.at[..., grid.ixzero, grid.iyzero].set(0.0)


class Bracket:
    """Evaluate the perpendicular bracket on centres and couple opposite parities on faces.

    The potentials depend on parallel velocity only through a factor, so their gradients are
    computed once for all parallel velocities.
    """

    def __init__(self, op):
        self.flutter = op.p.nlapar
        self.maps = [(chain, centre_to_face(chain.grid)) for chain in op.chains]
        self.op = op
        inputs = _z2z_inputs(op.c.pre)
        self.products = [Products(op, i, inputs) for i in (0, 1)]
        real = np.float32 if op.p.mixed_precision else np.float64
        self.scale, self.back, self.lifts, self.factors = [], [], [], []
        speed = 1.0
        if self.flutter:
            vfac = np.asarray(op.f.pre.fields.apar_chi_vfac)
            speed = vfac / vfac[..., -1:, :, :, :, :]
        for grid, shape, vfac in zip(op.grids, op.shapes, (1.0, speed), strict=True):
            dum = np.asarray(grid.pre.spectral.dum_s)[:, None, None]
            scale = np.cbrt(np.asarray(grid.mass) * dum / np.asarray(grid.fz))
            shape = (*shape[:-2], 1, 1)
            tables = scale, scale / np.asarray(grid.mass), scale * np.asarray(grid.fz) * vfac
            scale, back, lift = (self.columns(np.broadcast_to(x, shape)) for x in tables)
            factor = lift[:, :, :1, :1] / lift[-1:, :, :1, :1]
            if not np.allclose(factor * lift[-1:], lift, rtol=1e-12, atol=0):
                raise ValueError("Expected potentials with a separate factor in parallel velocity")
            self.scale.append(scale)
            self.back.append(back)
            self.lifts.append(lift[-1])
            self.factors.append(factor.astype(real))

        # each block holds the complex gradients of the states and their products
        spectral = op.c.pre.spectral
        columns = int(np.prod(self.scale[0].shape[1:3]))
        planes = columns * 4 * (2 if self.flutter else 1) * self.products[1].count
        self.blocks = _nl_v_chunks(
            len(self.scale[0]),
            planes,
            np.dtype(real).itemsize * int(spectral.mrad) * int(spectral.mphi),
        )

    @staticmethod
    def columns(x):
        """Return the array with axes (velocity, species, magnetic moment, node, kx, ky)."""
        if x.ndim == 5:
            return x[:, None]
        return x.swapaxes(0, 1)

    def faces(self, x):
        """Interpolate along each connected chain and duplicate shared faces."""
        values = [apply(chain.gather(x, 0)) for chain, apply in self.maps]
        return self.op.scatter(values, 1, shape=x.shape[:-3])

    def centres(self, x):
        """Sum duplicate faces before applying each local interpolation transpose."""
        x = self.op.join(x, average=False)
        values = []
        for chain, apply in self.maps:
            y = chain.gather(x, 1)
            source = jax.ShapeDtypeStruct((*y.shape[:-1], len(chain.grid.x)), y.dtype)
            values.append(jax.linear_transpose(apply, source)(y)[0])
        return self.op.scatter(values, 0, shape=x.shape[:-3])

    def __call__(self, state, field):
        """Evaluate independent velocity columns in blocks of bounded working memory."""
        centre, face = self.products
        even, odd = (lift * self.columns(u)[-1] for lift, u in zip(self.lifts, field, strict=True))
        fields = [
            centre.gradients(even, potential=True),
            face.gradients(self.faces(even), potential=True),
        ]
        if self.flutter:
            fields.append(face.gradients(odd, potential=True))

        def block(x):
            return x.reshape(self.blocks, -1, *x.shape[1:])

        columns = [self.columns(x) for x in state]
        args = columns, self.scale, self.back, self.factors
        if self.blocks == 1:
            rates = self._form(fields, *args)
        else:
            rates = jax.lax.map(lambda x: self._form(fields, *x), jax.tree.map(block, args))
        return tuple(
            (r.reshape(x.shape) if x.ndim == 5 else r.reshape(col.shape).swapaxes(0, 1)) / w
            for r, x, col, w in zip(rates, state, columns, self.op.divisors, strict=True)
        )

    def _form(self, fields, state, scale, back, factors):
        """Apply the even-even term locally and use the transpose for the odd-odd return."""
        centre, face = self.products
        e, o = (s * x for s, x in zip(scale, state, strict=True))
        even = centre((centre.gradients(e), fields[0], factors[0]))
        moving = face.gradients(o)
        terms = [(moving, fields[1], factors[0])]
        if self.flutter:
            terms.append((face.gradients(self.faces(e)), fields[2], factors[1]))
            even += self.centres(face((moving, fields[2], factors[1])))
        return back[0] * even * self.op.present, back[1] * face(*terms)
