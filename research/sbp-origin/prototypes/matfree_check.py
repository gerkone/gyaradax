"""Check the matrix-free orbit form against Prod.Kx (pairwise folded construction)."""
import numpy as np
from prod import Prod, TMP, MAS
for scheme, ns in (("sbp_4_1", 18), ("sbp_4_2", 19), ("sbp_4_2", 18)):
    p = Prod(scheme, ns, merge="half")
    nv, size = p.nv, ns * p.nv
    worst = 0.0
    vth = np.sqrt(TMP / MAS)
    wmu = np.asarray(p.geom["intmu"]).ravel()
    rng = np.random.default_rng(0)
    for b, blk in enumerate(p.blocks):
        act, a, C = blk["act"], blk["a"], np.stack(blk["C"])
        lo = np.array([np.flatnonzero(r).min() for r in act]); hi = np.array([np.flatnonzero(r).max() for r in act])
        x = rng.normal(size=(ns, nv)) * act
        k = np.arange(nv)
        ext = np.where(k[None] < lo[:, None], x[np.arange(ns), lo][:, None],
                       np.where(k[None] > hi[:, None], x[np.arange(ns), hi][:, None], x))
        S = p.S
        Cx = np.einsum("ikl,il->ik", C, ext)
        Sx = S @ ext
        y = -0.5 * (a * Sx + S @ (a * ext) + np.einsum("ikl,il->ik", C, Sx) - S @ Cx)
        # fold inactive outputs to the edge node of each cell
        out = y * act
        for i in range(ns):
            out[i, lo[i]] += y[i, :lo[i]].sum(); out[i, hi[i]] += y[i, hi[i] + 1:].sum()
        s_ = blk["species"]; j = b % len(wmu)
        out *= wmu[j] * TMP[s_] * vth[s_]
        ref = (p.Kx[b * size:(b + 1) * size, b * size:(b + 1) * size] @ x.ravel()).reshape(ns, nv)
        worst = max(worst, np.abs(out - ref).max() / np.abs(ref).max())
    print(scheme, ns, "matrix-free vs pairwise:", f"{worst:.1e}")
