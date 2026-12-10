"""Open-face SAT: algebra of the characteristic penalty and face-energy positivity on the benchmark box.

Usage: s2_face_energy.py CODE [nvpar nmu]
The spatial grid is configs/kinetic/nonlinear/benchmark.yaml (production: ns 18, nkx 192, nky 32,
shat 3.82). The velocity grid is a reduced TEST grid (default 16 x 6) to keep the face table small.
"""
import sys, time, json
import numpy as np

code = sys.argv[1]
nvpar, nmu = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (16, 6)
sys.path.insert(0, code)

# --- part a: algebra with random data
rng = np.random.default_rng(0)
worst = 0
for trial in range(200):
    n = 12
    v = rng.normal(size=n)
    u = rng.normal(size=(n, 2))
    E = np.eye(n) + u @ u.T * rng.uniform(0.1, 50)
    w, Vb = np.linalg.eigh(E)
    root = (Vb * np.sqrt(w)) @ Vb.T
    A = root @ np.diag(v) @ root
    s, m = np.linalg.eigh(A)
    Ap = (m * np.maximum(s, 0)) @ m.T
    iroot = np.linalg.inv(root)
    Sigma = iroot @ Ap @ iroot
    form = np.diag(v) / 2 - Sigma
    target = -0.5 * iroot @ ((m * np.abs(s)) @ m.T) @ iroot
    worst = max(worst, np.abs(form - target).max() / np.abs(target).max())
    assert np.linalg.eigvalsh((form + form.T) / 2).max() < 1e-10
    # diagonal upwind penalty on the same trace variable is also dissipative, for any E
    diag = np.diag(v) / 2 - np.diag(np.maximum(v, 0))
    assert np.linalg.eigvalsh(diag).max() <= 0
    # inertia: number of incoming characteristics equals the number of incoming velocities
    assert (s > 0).sum() == (v > 0).sum()
print("a) D/2 - Sigma = -|A|/2 in E^-1/2 coordinates, max rel err", worst)
print("   diagonal upwind penalty D/2 - D_+ = -|D|/2 <= 0 holds without any E; inertia matches")

# --- part b: face energies on the benchmark spatial grid
from omegaconf import OmegaConf
import jax
jax.config.update("jax_enable_x64", True)
from gyaradax.core.params import gkparams_from_config
from gyaradax.geometry.geom import compute_geometry_from_config
from gyaradax.operators import sbp_parallel as sp
from gyaradax.operators.precompute import _linear_coefficients
from gyaradax.solver.driver import _ensure_species_arrays

cfg = OmegaConf.load(f"{code}/configs/kinetic/nonlinear/benchmark.yaml")
cfg.grid.nvpar, cfg.grid.nmu = nvpar, nmu
cfg.geometry.dvp = 2 * 3.0 / nvpar
records = []
orig_incoming, orig_validate = sp._incoming, sp._validate_cells
stats = {}

def incoming(energy, normal, velocity):
    eig = np.linalg.eigvalsh((energy + energy.T) / 2)
    stats.setdefault("face_min", []).append(eig[0])
    stats.setdefault("face_asym", []).append(np.abs(energy - energy.T).max())
    if eig[0] <= 0:
        return np.zeros_like(energy)
    return orig_incoming(energy, normal, velocity)

def validate(columns, rows):
    r = np.linalg.qr(np.concatenate((columns, rows), axis=2), mode="r")
    left, right = np.split(r, 2, axis=2)
    update = left @ right.swapaxes(1, 2)
    stats.setdefault("cell_min", []).append(1 + np.linalg.eigvalsh((update + update.swapaxes(1, 2)) / 2).min())

sp._incoming, sp._validate_cells = incoming, validate
for scheme in ("sbp_4_1", "sbp_4_2"):
    for label, over in (("es", {}), ("apar b0.005", dict(nlapar=True, beta=0.005)),
                        ("apar+bpar b0.005", dict(nlapar=True, nlbpar=True, beta=0.005)),
                        ("apar+bpar b0.05", dict(nlapar=True, nlbpar=True, beta=0.05))):
        for faces in ("analytic", "sampled"):
            stats.clear()
            t0 = time.time()
            params = gkparams_from_config(cfg, backend="jax", mixed_precision=False, parallel_closure=scheme, **over)
            geom = _ensure_species_arrays(compute_geometry_from_config(cfg), params)
            if faces == "sampled":
                geom = {k: v for k, v in geom.items() if not k.startswith("face_")}
            pre = _linear_coefficients(geom, params)
            try:
                sbp = sp.precompute_sbp_parallel(geom, params, pre)
                err = ""
            except Exception as e:  # noqa
                err = repr(e)[:120]
            fm = np.array(stats.get("face_min", [np.nan]))
            row = dict(scheme=scheme, fields=label, faces=faces, nfaces=len(fm), face_min=float(np.nanmin(fm)),
                       n_indefinite=int((fm <= 0).sum()), face_asym=float(np.max(stats.get("face_asym", [0]))),
                       cell_min=float(np.min(stats.get("cell_min", [np.nan]))), error=err, wall=time.time() - t0,
                       grid=dict(ns=int(cfg.grid.ns), nkx=int(cfg.grid.nkx), nky=int(cfg.grid.nky), nvpar=nvpar, nmu=nmu))
            print(json.dumps(row), flush=True)
