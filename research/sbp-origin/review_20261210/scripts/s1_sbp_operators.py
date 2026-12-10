"""Exact checks of the sbp_4_1 / sbp_4_2 block operators (rational arithmetic)."""
import sys
from fractions import Fraction as Fr

import numpy as np

sys.path.insert(0, sys.argv[1])
from gyaradax.operators.sbp_parallel import _boundary_rows, block_weights


def exact(scheme, n):
    if scheme == "sbp_4_1":
        end = [Fr(25, 24), Fr(23, 24)]
        trace = [Fr(3, 2), Fr(-1, 2)]
        upper = [Fr(5, 6)]
    else:
        end = [Fr(433, 384), Fr(285, 384), Fr(451, 384), Fr(367, 384)]
        trace = [Fr(15, 8), Fr(-10, 8), Fr(3, 8), Fr(0)]
        upper = [Fr(x, 768) for x in (985, -316, 51, 705, -200, 597)]
    w = len(trace)
    H = end + [Fr(1)] * (n - 2 * w) + end[::-1]
    S = [[Fr(0)] * n for _ in range(n)]
    for i in range(n):
        for off, c in ((1, Fr(2, 3)), (2, Fr(-1, 12))):
            if i + off < n:
                S[i][i + off] = c
    iu = [(i, j) for i in range(w) for j in range(i + 1, w)]
    for (i, j), v in zip(iu, upper):
        S[i][j] = v
        S[n - 1 - j][n - 1 - i] = v
    for i in range(n):
        for j in range(i):
            S[i][j] = -S[j][i]
    tl = trace + [Fr(0)] * (n - w)
    tr = tl[::-1]
    Q = [[S[i][j] + (tr[i] * tr[j] - tl[i] * tl[j]) / 2 for j in range(n)] for i in range(n)]
    return H, Q, tl, tr


for scheme, n in (("sbp_4_1", 12), ("sbp_4_2", 16)):
    H, Q, tl, tr = exact(scheme, n)
    # code tables agree with the rational reconstruction
    rows, trace = _boundary_rows(scheme)
    wdt, sup = rows.shape
    code = np.array([[float(Q[i][j]) for j in range(sup)] for i in range(wdt)])
    print(scheme, "code rows vs rational", np.abs(code - rows).max(),
          "norm", np.abs(block_weights(scheme, n) - np.array(H, float)).max())
    sbp = max(abs(Q[i][j] + Q[j][i] - (tr[i] * tr[j] - tl[i] * tl[j])) for i in range(n) for j in range(n))
    print("  Q+Q^T - (tR tR^T - tL tL^T) exact max:", sbp, " min norm weight:", min(H))
    # cell centres x_i = i + 1/2, faces at 0 and n
    x = [Fr(2 * i + 1, 2) for i in range(n)]
    for p in range(6):
        d = [sum(Q[i][j] * x[j] ** p for j in range(n)) / H[i] for i in range(n)]
        ex = [p * xi ** (p - 1) if p else Fr(0) for xi in x]
        err = [abs(a - b) for a, b in zip(d, ex)]
        nb = len([1 for t in tl if t != 0]) + (1 if scheme == "sbp_4_2" else 0)
        quad = sum(h * xi ** p for h, xi in zip(H, x)) - Fr(n ** (p + 1), p + 1)
        tL = sum(t * xi ** p for t, xi in zip(tl, x)) - (Fr(0) ** p if p else 0)
        tR = sum(t * xi ** p for t, xi in zip(tr, x)) - Fr(n) ** p
        if p == 0:
            tL = sum(tl) - 1
        print(f"  deg {p}: max D err boundary {float(max(err[:len(tl)//1][:4] + err[-4:])):.3e} interior {float(max(err[4:-4])):.3e}"
              f"  quadrature err {float(quad):.3e}  trace err L {float(tL):.3e} R {float(tR):.3e}")
    # periodic chain: self link, spectrum of H^-1 Q_periodic
    Hf = np.array(H, float)
    Qf = np.array([[float(v) for v in r] for r in Q])
    tlf, trf = np.array(tl, float), np.array(tr, float)
    Qp = Qf + (np.outer(tlf, tlf) - np.outer(tlf, trf)) / 2 + (np.outer(trf, tlf) - np.outer(trf, trf)) / 2
    print("  periodic: skew err", np.abs(Qp + Qp.T).max(), "row sums", np.abs(Qp.sum(1)).max(),
          "spectral radius of H^-1 Q", np.abs(np.linalg.eigvals(Qp / Hf[:, None])).max())
    for m in (5, 8, 9, 16, 17, 32, 33):
        if scheme == "sbp_4_2" and m < 8:
            continue
        H2, Q2, a, b = exact(scheme, m)
        Q2 = np.array([[float(v) for v in r] for r in Q2]); a = np.array(a, float); b = np.array(b, float)
        Qp = Q2 + (np.outer(a, a) - np.outer(a, b)) / 2 + (np.outer(b, a) - np.outer(b, b)) / 2
        sv = np.linalg.svd(Qp, compute_uv=False)
        print(f"    ns {m}: periodic kernel dim {int((sv < 1e-12 * sv[0]).sum())}, rho {np.abs(np.linalg.eigvals(Qp / np.array(H2, float)[:, None])).max():.4f}")
