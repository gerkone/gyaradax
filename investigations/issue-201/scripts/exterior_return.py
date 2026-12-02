"""Sparse two-field operator of the 3559 open GKW chain with the single curvature square.

The four damping end rows interpolate between native and square rows by the end fraction.
single_square_ends.py drives the branch continuation.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator, eigs, splu

from gyaradax.backends import create_ops
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.params import gkparams_from_config
from gyaradax.core.state import GKPre
from gyaradax.io.gkw import load_geometry
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import _ensure_species_arrays


def axis(values, dim):
    shape = [1] * 6
    shape[dim] = -1
    return jnp.asarray(values).reshape(shape)


def pack(x):
    return np.asarray(x).transpose(0, 2, 1, 3, 4, 5).ravel()


def center(x, n):
    """Restrict a packed vector to n central spatial cells per velocity."""
    start = (x.shape[-1] - n) // 2
    return x[..., start:start+n]


def overlap(a, b):
    return abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))


class Chain:
    def __init__(self, config, grid, turns, points, *, single_square_ends):
        ns = turns * points
        cfg = OmegaConf.load(config)
        cfg.grid.ns = ns
        cfg.grid.nperiod = (turns + 1) // 2
        cfg.geometry.sgr_dist = 1 / points
        cfg.run.data_dir = str(grid)
        p = gkparams_from_config(cfg, backend='jax', mixed_precision=False)
        geo = _ensure_species_arrays(load_geometry(str(grid)), p)
        ds = float(geo['sgr_dist'])
        np.testing.assert_allclose(ds, 1/points)
        pre = linear_precompute(geo, p)
        off = replace(p, disp_par=0.)
        tab = dict(linear_precompute(geo, off).items())
        shape = (2, 32, 8, ns, 1, 1)
        assert pre['phi_weight'].shape == shape
        n = np.prod(shape)
        s = np.arange(n) % ns
        v = np.arange(n) // ns % 32

        def unpack(x):
            return x.reshape(2, 8, 32, ns).transpose(0, 2, 1, 3)[..., None, None]

        F = axis(p.signz, 0)/axis(p.tmp, 0)*pre['fmaxwl']
        tab = GKPre(tab)
        ops = create_ops(tab, backend='jax', mixed_precision=False)
        w = (axis(geo['intvp'], 1)*axis(geo['intmu'], 2)*axis(p.de, 0)*axis(p.tmp, 0)
             / (abs(axis(geo['ffun'], 3))*pre['fmaxwl']))
        u = F*pre['bessel']
        rho = w*u
        norm = jnp.sum(rho*u, axis=(0, 1, 2), keepdims=True)
        unit = u/norm
        r = 1 + norm / (-pre['phi_diag']/(geo['bn']*abs(geo['ffun'])).reshape(ns,1,1))
        wk = (w*p.disp_par*pre['abs_dum2_par']/(12*ds))[:, :, :, 1:-1]

        def moment(f):
            return jnp.sum(rho*f, axis=(0, 1, 2), keepdims=True)

        def curvature(f):
            diff = wk*jnp.diff(f, n=2, axis=3)
            return -jnp.diff(jnp.pad(diff, [(0,0)]*3+[(2,2),(0,0),(0,0)]), n=2, axis=3)/w

        # Only the four damping end rows interpolate. The physical streaming
        # and field rows remain native.
        end = jnp.asarray(pre['par_stencil_class']) != 2
        retention = jnp.where(end, single_square_ends, 1.)
        native_ops = create_ops(pre, backend='jax', mixed_precision=False)

        def local(f, phi, apar):
            physical = ops.linear_rhs(f, phi, geo, off, tab, apar=apar)
            raw = curvature(f)
            if single_square_ends < 1:
                native = native_ops.linear_rhs(f, phi, geo, p, pre, apar=apar) - physical
                raw = retention*raw + (1-retention)*native
            return physical + raw

        zero = jnp.zeros((ns, 1, 1), dtype=jnp.complex128)
        kinetic = jax.jit(lambda g: local(g, zero, zero))
        field = jax.jit(lambda phi, a: local(g_to_f(jnp.zeros(shape, complex), a, p, tab), phi, a))

        @jax.jit
        def direct(g):
            phi, a, _ = ops.compute_fields(g, geo, p, tab)
            f = g_to_f(g, a, p, tab)
            return local(f, phi, a) + unit*retention*(1/r-1)*moment(curvature(f))

        def probe(columns, apply, size):
            rows, cols, data = [], [], []
            for vec, col in columns:
                result = pack(apply(vec))
                take = np.flatnonzero(result)
                rows.append(take)
                cols.append(col[take])
                data.append(result[take])
            return sparse.coo_matrix((np.concatenate(data), (np.concatenate(rows),
                                     np.concatenate(cols))), shape=(n, size)).tocsr()

        # Field-free operator has radius at most four in each coordinate.
        idx = np.arange(n)
        kinetic_columns = ((unpack(((v%9==iv) & (s%9==i)).astype(complex)),
                            idx + ((iv-v+4)%9-4)*ns + (i-s+4)%9-4)
                           for iv in range(9) for i in range(9))
        self.A = probe(kinetic_columns, kinetic, n)
        field_columns = []
        for k in range(2):
            for i in range(9):
                pattern = (np.arange(ns)%9==i).astype(complex).reshape(ns,1,1)
                field_columns.append((((pattern,zero) if k==0 else (zero,pattern)),
                                      k*ns + s + (i-s+4)%9-4))
        field_B = probe(field_columns, lambda vec: field(*vec), 2*ns)

        def column(values):
            return sparse.csr_matrix((pack(np.broadcast_to(values, shape)), (idx,s)), shape=(n,ns))

        # B maps phi, A_parallel and a scalar charge correction into g-dot.
        # C reconstructs all three from g, including the g-to-f field shift.
        apar = column(pre['apar_weight']/pre['apar_diag']).T
        field_C = sparse.vstack([column(-pre['phi_weight']/pre['phi_diag']).T, apar])
        diff = sparse.kron(sparse.eye(n//ns), sparse.diags([1.,-2.,1.],[0,1,2],
                           shape=(ns-2,ns)), format='csr')
        scalar = -sparse.diags(1/pack(w)) @ diff.T @ sparse.diags(pack(wk)) @ diff
        rd = column(rho).T @ scalar
        e = column(unit)
        def diagonal(values):
            return sparse.diags(np.asarray(values).ravel())
        correction = diagonal(retention) @ diagonal(1/r-1) @ rd

        def work(x, cells=None):
            phi, a, _ = ops.compute_fields(unpack(x), geo, p, tab)
            f = g_to_f(unpack(x), a, p, tab)
            h = f + u*phi
            # Independently isolate damping by subtracting the native physical RHS.
            damping = direct(unpack(x)) - ops.linear_rhs(f, phi, geo, off, tab, apar=a)
            width = ns if cells is None else cells
            first = (ns-width)//2
            last = first+width-1
            inside = slice(first, last+1)
            def restrict(values):
                return values[:, :, :, inside]
            twice_energy = jnp.vdot(restrict(w*h), restrict(unpack(x))).real
            measured = jnp.vdot(restrict(w*h), restrict(damping)).real
            bf = jnp.diff(f, n=2, axis=3)
            # wk and bf are indexed by the left cell of the internal triple.
            loss = jnp.sum((wk*abs(bf)**2)[:, :, :, first:last-1])
            face_work = 0.
            if width < ns:
                q = jnp.pad(wk*bf, [(0, 0)]*3+[(1, 1), (0, 0), (0, 0)])
                for edge, step in [(first, 1), (last, -1)]:
                    trace = f[:, :, :, edge]
                    inward = f[:, :, :, edge+step] - trace
                    q0 = q[:, :, :, edge]
                    face_work += (jnp.vdot(trace, q0-q[:, :, :, edge-step])
                                  - jnp.vdot(inward, q0)).real
            return float(measured/twice_energy), float(loss/twice_energy), float(face_work/twice_energy)
        self.damping_budget = work
        self.B = sparse.hstack([field_B, e], format='csr')
        self.C = sparse.vstack([field_C, correction + (correction @ column(pre['g2f_factor'])) @ apar],
                               format='csr')
        self.ns = ns
        self.W = pack(jnp.sqrt(w)).reshape(-1,ns)
        self.direct = lambda x: pack(direct(unpack(x)))
        rng = np.random.default_rng(3559)
        x = rng.normal(size=n) + 1j*rng.normal(size=n)
        y = self.direct(x)
        assert np.linalg.norm(self.action(x)-y)/np.linalg.norm(y) < 2e-12

    def action(self, x):
        return self.A@x + self.B@(self.C@x)

    def candidates(self, shift, seed, adjoint=False, count=8):
        A, B, C = self.A, self.B, self.C
        if adjoint:
            A, B, C = A.conj().T, C.conj().T.tocsr(), B.conj().T.tocsr()
        size = 32*self.ns
        def factor(start):
            sl = slice(start,start+size)
            lu = splu((A[sl,sl]-shift*sparse.eye(size)).tocsc())
            block = B[sl].tocsr()
            response = lu.solve(np.asfortranarray(block.toarray()))
            return sl, lu, block, C[:,sl]@response
        with ThreadPoolExecutor(4) as pool:
            blocks = list(pool.map(factor, range(0, A.shape[0], size)))
        schur = linalg.lu_factor(np.eye(B.shape[1]) + sum(q[3] for q in blocks))
        def inverse(rhs):
            z = np.concatenate([lu.solve(rhs[sl]) for sl,lu,_,_ in blocks])
            fields = linalg.lu_solve(schur,C@z)
            return z - np.concatenate([lu.solve(b@fields) for _,lu,b,_ in blocks])
        vals, vecs = eigs(LinearOperator(A.shape, inverse, dtype=complex), k=count,
                          v0=seed, tol=2e-11, which='LM')
        return shift+1/vals, vecs
