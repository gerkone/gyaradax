r"""Case 3559 characteristic closure on nested open GKW chains.

From the repository root on the lab machines, run

    base=/system/user/publicwork/volkmann
    bundle=$base/issue201.I85RLq/issue201
    grids=$base/issue201-exterior.gO6D9q
    export PYTHONPATH=$bundle/src-3559 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    /system/apps/userenv/volkmann/jax_env/bin/python -Bu investigations/issue-201/scripts/exterior_return.py \
        --config "$bundle/out_3559/config.yaml" --grids "$base/issue201-refinement.GUo30C/grid32" \
        "$grids/grid5" "$grids/grid7" "$grids/grid9" "$grids/grid11" \
        --seed "$base/issue201-field-space.CuzIdg/bulk/slow-32.npz" \
        --rate=-.031829205375625155-.35976850234892127j --output result.csv

Each GKW export uses the grid32 input and executable with N_s_grid = 32*turns
and nperiod = (turns+1)/2.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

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
    def __init__(self, config, grid, turns, points, *, single_square_ends=None):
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
        if single_square_ends is None:
            # Antisymmetric fourth-order derivative, with corrected nearest
            # edge to give +1/2 and -1/2 row sums on the two faces.
            upper = sparse.diags([8/12, -1/12], [1, 2], shape=(ns, ns))
            skew = upper - upper.T
            sums = np.zeros(ns)
            sums[[0, -1]] = [.5, -.5]
            near = sparse.diags(np.cumsum(sums - np.asarray(skew.sum(1)).ravel())[:-1], 1)
            q = (skew + near - near.T).toarray()
            table = np.zeros((5, 9))
            for cls, i in enumerate([0, 1, ns//2, ns-2, ns-1]):
                cells = np.arange(max(0, i-4), min(ns, i+5))
                table[cls, 4+cells-i] = q[i, cells]
            face = np.zeros_like(table)
            face[[0, -1], 4] = .5
            stream = (pre['upar']*table - abs(pre['upar'])*face)/ds
            tab.update(s_upar_tab=stream, s_t7_tab=F*stream)
        tab = GKPre(tab)
        ops = create_ops(tab, backend='jax', mixed_precision=False)
        w = (axis(geo['intvp'], 1)*axis(geo['intmu'], 2)*axis(p.de, 0)*axis(p.tmp, 0)
             / (abs(axis(geo['ffun'], 3))*pre['fmaxwl']))
        u = F*pre['bessel']
        rho = w*u
        norm = jnp.sum(rho*u, axis=(0, 1, 2), keepdims=True)
        unit = u/norm
        r = 1 + norm / (-pre['phi_diag']/(geo['bn']*abs(geo['ffun'])).reshape(ns,1,1))
        scale = jnp.sqrt(r-1)
        wk = (w*p.disp_par*pre['abs_dum2_par']/(12*ds))[:, :, :, 1:-1]

        def moment(f):
            return jnp.sum(rho*f, axis=(0, 1, 2), keepdims=True)

        def curvature(f):
            diff = wk*jnp.diff(f, n=2, axis=3)
            return -jnp.diff(jnp.pad(diff, [(0,0)]*3+[(2,2),(0,0),(0,0)]), n=2, axis=3)/w

        # In the single-square experiment only the four damping end rows
        # interpolate. The physical streaming and field rows remain native.
        if single_square_ends is not None:
            end = jnp.asarray(pre['par_stencil_class']) != 2
            retention = jnp.where(end, single_square_ends, 1.)
            native_ops = create_ops(pre, backend='jax', mixed_precision=False)

        def local(f, phi, apar):
            physical = ops.linear_rhs(f, phi, geo, off, tab, apar=apar)
            raw = curvature(f)
            if single_square_ends is not None and single_square_ends < 1:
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
            if single_square_ends is not None:
                return local(f, phi, a) + unit*retention*(1/r-1)*moment(curvature(f))
            return (local(f, phi, a) + unit*((1/r-1)*moment(curvature(f))
                    + scale/r*moment(curvature(scale*unit*moment(f)))))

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
        correction = diagonal(1/r-1) @ rd
        if single_square_ends is None:
            correction += diagonal(scale/r) @ (rd @ e) @ diagonal(scale) @ column(rho).T
        else:
            correction = diagonal(retention) @ correction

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


def run(args):
    previous = None
    for i, grid in enumerate(args.grids):
        turns = 3 + 2*i
        chain = Chain(args.config, grid, turns, args.points)
        if previous is None:
            lam = complex(args.rate)
            seed = pack(np.load(args.seed)['g'])
            vals, vecs = chain.candidates(lam+1e-5j, seed, count=1)
            np.testing.assert_allclose(vals[0], lam, atol=1e-8, rtol=0)
            lam, vec = vals[0], vecs[:,0]
            vals, vecs = chain.candidates(lam.conjugate()+1e-5j, vec, True, count=1)
            left = vecs[:,0]
            adj = chain.A.conj().T@left + chain.C.conj().T@(chain.B.conj().T@left)
            assert np.linalg.norm(adj-lam.conjugate()*left)/abs(lam)<1e-8
            baseline, short_rate, short_vec = chain, lam, vec
            rows = []
        else:
            n0 = baseline.ns
            seed = np.zeros_like(chain.W, dtype=complex)
            center(seed, previous.ns)[:] = vec.reshape(-1,previous.ns)
            # Search near the previous eigenvalue and the growing slow branch.
            candidates = []
            for shift in (lam+.0001j, .08-.49j, .14-.48j):
                vals, vecs = chain.candidates(shift, seed.ravel())
                for val, candidate in zip(vals, vecs.T):
                    restricted = center(candidate.reshape(chain.W.shape), n0)
                    score = overlap(restricted*baseline.W,
                                    center(vec.reshape(previous.W.shape), n0)*baseline.W)
                    if all(abs(val-q[1])>1e-7 for q in candidates):
                        candidates.append((score,val,candidate.copy()))
            candidates.sort(key=lambda q:q[0], reverse=True)
            score, lam, vec = candidates[0]
            print(turns, 'leading overlaps', [(round(q[0],5),q[1]) for q in candidates[:4]],flush=True)
            interior = center(vec.reshape(chain.W.shape),n0).copy()
            embedded = np.zeros_like(vec).reshape(chain.W.shape)
            center(embedded,n0)[:] = interior

            def restrict_action(x):
                return center(chain.action(x.ravel()).reshape(chain.W.shape),n0).ravel()
            retained = baseline.action(interior.ravel()) - restrict_action(embedded)
            # Both terms use the sign of lambda_short - lambda_long.
            exterior = -restrict_action(vec-embedded.ravel())
            pairing = np.vdot(left,interior)
            row_term, return_term = (np.vdot(left,x)/pairing for x in (retained,exterior))
            error = abs(row_term+return_term-(short_rate-lam))
            assert error<1e-8
            # Test equality of operators on common interior rows with all
            # boundary stencil support removed from the receiving interval.
            rand = np.random.default_rng(3559)
            test = rand.normal(size=interior.shape)+1j*rand.normal(size=interior.shape)
            center(embedded,n0)[:] = test
            short = baseline.action(test.ravel()).reshape(test.shape)
            central_error = np.linalg.norm((short-restrict_action(embedded).reshape(test.shape))[:,4:-4])/np.linalg.norm(short[:,4:-4])
            print('central operator mismatch',central_error,flush=True)
            assert central_error<1e-10
            weighted = vec.reshape(chain.W.shape)*chain.W
            norm_sq = np.vdot(weighted, weighted).real
            edge = args.points
            shell_fraction = (np.linalg.norm(weighted[:, :edge])**2
                              + np.linalg.norm(weighted[:, -edge:])**2) / norm_sq
            previous_weighted = previous.W * seed[:, edge:-edge]
            def full_overlap(candidate):
                common = center(candidate.reshape(chain.W.shape), previous.ns)
                return overlap(previous.W * common, previous_weighted)
            other_full_overlap = max(full_overlap(entry[2]) for entry in candidates[1:])
            rows.append(dict(turns=turns,points=args.points,gamma=lam.real,omega=lam.imag,
                        short_gamma=short_rate.real,short_omega=short_rate.imag,
                        previous_overlap=score,runner_up_overlap=candidates[1][0],
                        previous_domain_overlap=full_overlap(vec),
                        other_previous_domain_overlap=other_full_overlap,
                        outer_turn_pair_fraction=shell_fraction,
                        short_overlap=overlap(interior*baseline.W,short_vec.reshape(interior.shape)*baseline.W),
                        exterior_weight_fraction=1-(np.linalg.norm(center(weighted,n0))/np.linalg.norm(weighted))**2,
                        normalized_pairing=abs(pairing)/np.linalg.norm(interior)/np.linalg.norm(left),
                        row_gamma=row_term.real,row_omega=row_term.imag,
                        exterior_gamma=return_term.real,exterior_omega=return_term.imag,
                        identity_error=error,central_operator_error=central_error))
        residual = np.linalg.norm(chain.direct(vec)-lam*vec)/np.linalg.norm(lam*vec)
        assert residual<1e-8
        print(turns,lam,residual,flush=True)
        if turns>3:
            rows[-1]['direct_residual'] = residual
            with args.output.open('w') as fp:
                writer = csv.DictWriter(fp, fieldnames=rows[0],lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
        previous = chain


if __name__ == '__main__':
    enable_x64()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grids', nargs='+', type=Path, required=True,
                        help='GKW exports for successive odd extents starting with three turns')
    for arg in ['config','seed','output']:
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--rate',required=True,help='archived three-turn characteristic eigenvalue')
    parser.add_argument('--points',type=int,default=32)
    args = parser.parse_args()
    if len(args.grids) < 2:
        parser.error("--grids requires the three-turn baseline and at least one extension")
    run(args)
