"""Manufactured parallel-boundary test for the 3559 two-field circular deck.

Run each resolution in a fresh process. CSV output goes to stdout.
"""
import argparse
import csv
import sys

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from scipy import sparse
from scipy.linalg import eigh

from gyaradax.backends import create_ops
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.params import gkparams_from_config
from gyaradax.geometry.geom import compute_geometry_from_config
from gyaradax.geometry.lapillonne import _circular_geometry, _poloidal_angle
from gyaradax.io.gkw import load_geometry
from gyaradax.operators.fields import _compute_fields, g_to_f
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import _ensure_species_arrays


class Grid:
    def __init__(self, cfg, count, *, faces=False, export=None):
        cfg.grid.ns = count
        cfg.geometry.sgr_dist = 3 / count
        self.params = gkparams_from_config(cfg, backend="jax", mixed_precision=False)
        geometry = compute_geometry_from_config(cfg) if export is None else load_geometry(export)
        self.geo = geo = _ensure_species_arrays(geometry, self.params)
        # The single-mode analytic grid generator centers kx at zero. Use the
        # signed midplane kx specified by the exported single-mode deck.
        if export is None:
            geo["kxrh"] = jnp.array([cfg.geometry.kxmax])
        x = np.linspace(-1.5, 1.5, count) if faces else -1.5+(np.arange(count)+.5)*3/count
        if not faces:
            np.testing.assert_allclose(geo["sgrid"], x, atol=6e-6)
            geo["sgr_dist"] = 3/count
        self.x = x
        geom = cfg.geometry
        def angle(s):
            return _poloidal_angle(s, geom.eps)
        theta, dtheta = jax.jvp(angle, (jnp.asarray(x),), (jnp.ones(count),))
        if faces:
            cg = _circular_geometry(theta, geom.q, geom.shat, geom.eps, geom.signB, geom.signJ)
            geo.update(bn=cg["bn"], ffun=cg["ffun"], little_g=jnp.stack(
                [cg["metric"][:, 1, 1], cg["dzetadeps"], cg["metric"][:, 0, 0]], axis=-1))
        self.pre = pre = linear_precompute(geo, self.params)
        self.shape = pre["g2f_factor"].shape
        def axis(v, i):
            dims = [1] * 6
            dims[i] = -1
            return np.asarray(v).reshape(dims)
        self.F = self.pack(axis(self.params.signz, 0) / axis(self.params.tmp, 0) * pre["fmaxwl"])
        self.J = self.pack(pre["bessel"])
        self.u = self.F * self.J
        self.M = self.pack(axis(geo["intvp"], 1) * axis(geo["intmu"], 2)
                           * axis(self.params.de, 0) * axis(self.params.tmp, 0)
                           / (abs(axis(geo["ffun"], 3)) * pre["fmaxwl"]))
        self.U = self.pack(pre["upar"])
        self.rho = self.pack(pre["phi_weight"])
        self.L = -np.asarray(pre["phi_diag"]).reshape(-1, 1)
        self.r = 1 + (self.rho * self.u).sum(axis=1, keepdims=True) / self.L
        self.skin = self.pack(pre["g2f_factor"])
        self.current = self.pack(pre["apar_weight"]) / np.asarray(pre["apar_diag"]).reshape(-1, 1)
        self.kappa = self.pack(self.params.disp_par * pre["abs_dum2_par"]) / 12
        dB = np.asarray(geo["bn"] * geom.eps * jnp.sin(theta) * dtheta / (1 + geom.eps*jnp.cos(theta)))
        self.log_F_prime = self.pack(-2 * axis(geo["mugr"], 2) * axis(dB, 3))

    def pack(self, value):
        return np.moveaxis(np.broadcast_to(value, self.shape), 3, 0).reshape(len(self.x), -1)

    def unpack(self, value):
        return jnp.asarray(np.moveaxis(value.reshape(len(self.x), *self.shape[:3], 1, 1), 0, 3))

    def project(self, f):
        return self.u * (self.rho*f).sum(axis=1, keepdims=True) / (self.rho*self.u).sum(axis=1, keepdims=True)

    def solve_from_h(self, h):
        f = h + (1/self.r-1)*self.project(h)
        apar = (self.current*f).sum(axis=1, keepdims=True) / (1+(self.current*self.skin).sum(axis=1, keepdims=True))
        g = self.unpack(f-self.skin*apar)
        phi, actual_apar, _ = _compute_fields(g, self.geo, self.params, self.pre)
        actual_f = g_to_f(g, actual_apar, self.params, self.pre)
        np.testing.assert_allclose(self.pack(actual_f)+self.u*self.pack(phi), h, atol=2e-12)
        np.testing.assert_allclose(self.pack(actual_apar)[:, :1], apar, atol=2e-12)
        return actual_f, phi

    def square(self, f, norm, ds):
        mass = norm[:, None]*self.M
        def d0(v):
            q = (mass*self.kappa)[1:-1]*np.diff(v, n=2, axis=0)
            return -np.diff(np.pad(q, ((2, 2), (0, 0))), n=2, axis=0)/(ds*mass)
        scale = np.sqrt(self.r-1)
        action = d0(f) + scale*self.project(d0(scale*self.project(f)))
        return action+(1/self.r-1)*self.project(action)


class Face:
    def __init__(self, grid, i, normal):
        m = np.sqrt(grid.M[i])
        identity = np.eye(len(m))
        # T maps M^(1/2) g to M^(1/2) h. Charge of the odd Ampere
        # response vanishes by parity on this velocity grid.
        T = (identity + np.outer(m*grid.skin[i], grid.current[i]/m)
             + np.outer(m*grid.u[i], grid.rho[i]/(m*grid.L[i])))
        np.testing.assert_allclose(T, T.T, atol=1e-12)
        t, vectors = eigh(T)
        assert t.min() > 0
        root = (vectors*np.sqrt(t)) @ vectors.T
        self.speed, modes = eigh(normal * (root*grid.U[i]) @ root)
        self.to_h = (root @ modes) / m[:, None]
        self.from_h = (modes.T @ (vectors / np.sqrt(t)) @ vectors.T) * m
        # Excite the outgoing part of a smooth charge-carrying velocity profile.
        seed = self.from_h @ grid.u[i]
        self.trace = self.to_h @ np.where(self.speed < 0, seed, 0.)
        z = self.from_h @ self.trace
        np.testing.assert_allclose(z[self.speed > 0], 0., atol=1e-12)
        self.A = grid.M[i]*grid.U[i]
        self.flux = normal*np.dot(self.A, self.trace**2)/2
        assert self.flux < 0

    def penalty(self, h):
        return self.from_h.T @ (np.maximum(self.speed, 0)*(self.from_h @ h))


def difference(count, ds, extrapolate):
    links = np.full(count-1, 8/12)
    links[[0, -1]] = 10/12 if extrapolate else 7/12
    q = sparse.diags([links, np.full(count-2, -1/12)], [1, 2], shape=(count, count))
    q = q-q.T
    norm = np.ones(count)
    if extrapolate:
        t = np.zeros((2, count))
        t[0, :2], t[1, -2:] = [1.5, -.5], [-.5, 1.5]
        left, right = sparse.csr_matrix(t[0]), sparse.csr_matrix(t[1])
        boundary = right.T @ right-left.T @ left
        norm[[0, 1, -2, -1]] = np.array([25, 23, 23, 25])/24
        q = sparse.diags(1/norm) @ (q+boundary/2)
        np.testing.assert_allclose(q @ np.ones(count), 0, atol=1e-14)
        np.testing.assert_allclose(q @ (np.arange(count)+.5), 1, atol=1e-12)
    return (q/ds).tocsr(), norm


def run(config, points, profile, export):
    cfg = OmegaConf.load(config)
    assert cfg.geometry.geometry_model == "circ" and cfg.grid.nperiod == 2
    face_grid = Grid(cfg, 13, faces=True)
    faces = [Face(face_grid, 0, -1), Face(face_grid, -1, 1)]
    grid = Grid(cfg, 3*points, export=export)
    x, ds = (grid.x+1.5)[:, None]/3, 1/points
    left, right = [face.trace for face in faces]
    bulge = face_grid.u[0]
    if profile == "both":
        h = (1-x)*left + x*right + np.sin(np.pi*x)*bulge
        h_prime = (right-left+np.pi*np.cos(np.pi*x)*bulge)/3
        flux = sum(face.flux for face in faces)
    else:
        # Left-going outgoing packet, zero right trace, independent curvature.
        bulge = face_grid.skin[0]/max(abs(face_grid.skin[0]))
        h = (1-x)**2*left + x*(1-x)*bulge
        h_prime = (-2*(1-x)*left+(1-2*x)*bulge)/3
        flux = faces[0].flux
    f_jax, phi = grid.solve_from_h(h)
    f, psi = grid.pack(f_jax), grid.J*grid.pack(phi)
    U, M, F = grid.U, grid.M, grid.F
    A = M*U
    exact = U*(h_prime-grid.log_F_prime*F*psi)
    # A contains 1/F_M and U/|ffun| is constant for each velocity.
    volume = -A*grid.log_F_prime*h*(F*psi-h/2)
    q, ones = difference(len(x), ds, False)
    particle = U*(q@f + F*(q@psi))
    particle[[0,-1]] -= abs(U[[0,-1]])*h[[0,-1]]/(2*ds)
    particle += grid.square(f, ones, ds)
    d, norm = difference(len(x), ds, True)
    bulk_source = -(d@A)*h/(2*M)-U*(d@F)*psi
    new = (A*(d@h)+d@(A*h))/(2*M)+bulk_source
    particle_sat_delta = np.zeros_like(new)
    boundary_work = 0.
    for face, normal, edge in zip(faces, (-1, 1), ([0, 1], [-1, -2])):
        trace = np.array([1.5, -.5])
        hb = trace @ h[edge]
        lift = normal*(face.A*hb-trace @ (A*h)[edge])/2-face.penalty(hb)
        particle_penalty = np.maximum(normal*face.A, 0)*hb
        particle_sat_delta[edge] = (trace[:, None]*(face.penalty(hb)-particle_penalty)
                                    / (ds*norm[edge, None]*M[edge]))
        new[edge] += trace[:, None]*lift/(ds*norm[edge, None]*M[edge])
        boundary_work += normal*np.dot(face.A, hb**2)/2-hb @ face.penalty(hb)
    damping = grid.square(f, norm, ds)
    new += damping
    def work(rhs, weights):
        return ds*np.sum(weights[:, None]*M*h*rhs)
    np.testing.assert_allclose(work(new-bulk_source-damping, norm), boundary_work, atol=1e-11)
    assert work(damping, norm) <= 0
    ops = create_ops(grid.pre, backend="jax", mixed_precision=False)
    ops._linear_rhs_core = ops._linear_rhs_terms
    terms = ops.linear_rhs(f_jax, phi, grid.geo, grid.params, grid.pre)
    native = grid.pack(terms["I_par_streaming_plus_diss"]+terms["VII_landau_phi"])
    for name, rhs, weights in (("native", native, ones), ("particle", particle, ones), ("particle_projector", new+particle_sat_delta, norm),
                               ("coupled", new, norm)):
        scale = np.sqrt(np.max(np.sum(M*exact**2, axis=1)))
        err = np.sqrt(np.sum(M*(rhs-exact)**2, axis=1))/scale
        recovered = work(rhs, weights)-ds*np.sum(weights[:, None]*volume)
        yield dict(geometry="export" if export else "analytic", profile=profile, points=points, rows=name, end_relative=err[[0, 1, -2, -1]].max(),
                   interior_relative=err[2:-2].max(), exact_flux=flux, recovered_flux=recovered,
                   flux_relative=abs(recovered/flux-1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("points", type=int)
    parser.add_argument("--profile", choices=["both", "left"], default="both")
    parser.add_argument("--export", help="Use a matching GKW grid directory for the cell coefficients")
    args = parser.parse_args()
    enable_x64()
    probe = np.linspace(-70., 70., 512)
    np.testing.assert_allclose(jnp.arctan(probe), np.arctan(probe), atol=1e-14,
                               err_msg="Check XLA CPU math. On wasp set XLA_FLAGS=--xla_cpu_max_isa=SSE4_2")
    rows = list(run(args.config, args.points, args.profile, args.export))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
