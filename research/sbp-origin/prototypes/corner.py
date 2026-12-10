"""Corner-quadrature collision form: D = sum_j sum_quadrants (M_j/4) g^T T_j g, weights = lumped mass."""
import os
import sys, json
import numpy as np
from dataclasses import replace
from scipy.sparse import coo_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from cut_collisions import diffusion, stiffness as weak_stiffness
from collisions_spike import pair_coefficients, uncut
from prod import setup, TMP
from axis_test import analytic

def corner_stiffness(v, r, mass, active, coeff):
    """mass: (nv, nr) lumped mass including F_M (zero where inactive)."""
    nv, nr = active.shape
    dv, dr = v[1] - v[0], r[1] - r[0]
    idx = -np.ones((nv, nr), int); idx[active] = np.arange(active.sum())
    V, R = np.meshgrid(v, r, indexing="ij")
    s = np.sqrt(V**2 + R**2)
    pitch, radial = diffusion(s, coeff[0], coeff[2])
    n_ = np.stack((V / s, R / s), -1); t_ = np.stack((R / s, -V / s), -1)
    T = coeff[1] * (pitch[..., None, None] * t_[..., :, None] * t_[..., None, :]
                    + radial[..., None, None] * n_[..., :, None] * n_[..., None, :])
    rows, cols, vals = [], [], []
    for i, k in zip(*np.nonzero(active)):
        for sv in (-1, 1):
            for sr in (-1, 1):
                g = []  # gradient components as dicts {node: coef}
                ii, kk = i + sv, k + sr
                gv = {idx[i, k]: -sv / dv, idx[ii, k]: sv / dv} if 0 <= ii < nv and active[ii, k] else {}
                gr = {idx[i, k]: -sr / dr, idx[i, kk]: sr / dr} if 0 <= kk < nr and active[i, kk] else {}
                w = mass[i, k] / 4
                for a, ga in enumerate((gv, gr)):
                    for b, gb in enumerate((gv, gr)):
                        for p, cp in ga.items():
                            for q, cq in gb.items():
                                rows.append(p); cols.append(q); vals.append(w * T[i, k, a, b] * cp * cq)
    n = active.sum()
    return coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()

if __name__ == "__main__":
    for eps in (1e-6, 0.19):
        for nv, nm in ((32, 12), (64, 24), (128, 48), (256, 96)):
            geom, params = setup("sbp_4_2", 19, eps, nv, nm, 3.0)
            params = replace(params, coll_freq_override=True, coll_freq=0.1)
            v, mu, bf, dvg, wm = (np.asarray(geom[k]) for k in ("vpgr", "mugr", "bn", "intvp", "intmu"))
            coeff = pair_coefficients(params, 0, 0, TMP)
            i = int(np.argmax(bf)); b = bf[i]; bmin = b if eps < 1e-5 else bf.min()
            r = np.sqrt(2 * b * mu)
            V, R = np.meshgrid(v, r, indexing="ij")
            fm = np.exp(-(V**2 + R**2))
            mask = V**2 + (1 - bmin / b) * R**2 <= (v[-1] + dvg[0] / 2)**2
            mass2 = dvg[:, None] * wm * fm * mask
            weight = mass2[mask]
            # corner weights: mass in physical measure. intmu = 2 pi vperp dvperp, vperp = r/sqrt(B): rescale by B
            # so that corner weights and the physical-velocity gradients share the same measure as the weak form (2 pi r dr dv / B)
            C = corner_stiffness(v, r, mass2, mask, coeff)
            W = weak_stiffness(v, mu, b, bmin, mask, coeff, 1)
            G = uncut(geom, coeff, (True, True, True))[i]
            out = dict(eps=eps, grid=f"{nv}x{nm}")
            out["sym"] = float(abs(C - C.T).max() / abs(C).max())
            out["D1"] = float(np.abs(C @ np.ones(mask.sum())).max() / abs(C).max())
            if nv <= 64:
                ev = np.linalg.eigvalsh(C.toarray()); out["minEig"] = float(ev.min() / ev.max())
                out["radius_corner"] = float(np.abs(np.linalg.eigvals((C.toarray() / weight[:, None]))).max())
                out["radius_weak"] = float(np.abs(np.linalg.eigvals((W.toarray() / weight[:, None]))).max())
            for l in (0, 1, 2):
                exact, x = analytic(l, V, R, coeff)
                res = {}
                for name, S in (("corner", C), ("weak", W)):
                    num = np.zeros_like(x); num[mask] = -(S @ x[mask]) / weight
                    res[name] = num
                res["gkw"] = (G @ (fm * x).ravel()).reshape(x.shape) / fm
                for reg, sel in (("axis", R < 0.3), ("interior", (R >= 0.3) & (R < 1.8))):
                    sel = sel & (abs(V) < 1.8) & mask
                    ww = np.sqrt(mass2[sel]); nrm = np.linalg.norm(ww * exact[sel])
                    for name, num in res.items():
                        out[f"l{l}_{reg}_{name}"] = float(np.linalg.norm(ww * (num - exact)[sel]) / nrm)
            print(json.dumps(out), flush=True)
