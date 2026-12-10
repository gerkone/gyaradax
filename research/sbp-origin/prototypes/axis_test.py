"""Analytic test of the cut-cell weak form and the GKW stencil near the velocity axis.

Self operator L x = c (1/F_M) div(F_M D grad x), D = Dvv vv + Dth (I - vv), gyrophase symmetric.
For x = P_l(xi) g(v): L x = c [ (1/(F_M v^2)) (v^2 F_M Dvv g')' - l(l+1) Dth g / v^2 ] P_l(xi).
"""
import os
import sys, json
import numpy as np
from dataclasses import replace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cut_collisions import stiffness, diffusion
from collisions_spike import pair_coefficients, uncut
from prod import setup, TMP

def leg(l, xi):
    return [np.ones_like(xi), xi, (3 * xi**2 - 1) / 2][l]

def analytic(l, vpar, r, coeff):
    v = np.sqrt(vpar**2 + r**2); xi = vpar / v
    g = lambda s: s**l * np.exp(-s**2 / 4)
    dg = lambda s: (l * s**(l - 1) if l else 0 * s) * np.exp(-s**2 / 4) - s**(l + 1) / 2 * np.exp(-s**2 / 4)
    def flux(s):
        dth, dvv = diffusion(s, coeff[0], coeff[2])
        return s**2 * np.exp(-s**2) * dvv * dg(s)
    h = 1e-5 * np.maximum(v, 1e-2)
    radial = (flux(v + h) - flux(v - h)) / (2 * h) / (v**2 * np.exp(-v**2))
    dth, _ = diffusion(v, coeff[0], coeff[2])
    return coeff[1] * (radial - l * (l + 1) * dth * g(v) / v**2) * leg(l, xi), g(v) * leg(l, xi)

def main():
  rows = []
  for eps in (1e-6, 0.19):
      for nv, nm in ((32, 12), (64, 24), (128, 48), (256, 96)):
          geom, params = setup("sbp_4_2", 19, eps, nv, nm, 3.0)
          params = replace(params, coll_freq_override=True, coll_freq=0.1)
          v, mu, bf, dv, wm = (np.asarray(geom[k]) for k in ("vpgr", "mugr", "bn", "intvp", "intmu"))
          coeff = pair_coefficients(params, 0, 0, TMP)
          i = int(np.argmax(bf)); b = bf[i]
          r = np.sqrt(2 * b * mu)
          V, R = np.meshgrid(v, r, indexing="ij")
          fm = np.exp(-(V**2 + R**2))
          bmin = b if eps < 1e-5 else bf.min()
          mask = V**2 + (1 - bmin / b) * R**2 <= (v[-1] + dv[0] / 2)**2
          weight = (dv[:, None] * wm * fm)[mask]
          S = stiffness(v, mu, b, bmin, mask, coeff, 1)
          G = uncut(geom, coeff, (True, True, True))[i]
          regions = {"axis": (R < 0.3) & (abs(V) < 1.8), "interior": (R >= 0.3) & (R < 1.8) & (abs(V) < 1.8)}
          for l in (0, 1, 2):
              exact, x = analytic(l, V, R, coeff)
              weak = np.zeros_like(x); weak[mask] = -(S @ x[mask]) / weight
              gkw = (G @ (fm * x).ravel()).reshape(x.shape) / fm
              for name, sel in regions.items():
                  sel = sel & mask
                  w = np.sqrt(dv[:, None] * wm * fm)[sel]
                  nrm = np.linalg.norm(w * exact[sel])
                  rows.append(dict(eps=eps, nv=nv, nmu=nm, l=l, region=name,
                                   weak=float(np.linalg.norm(w * (weak - exact)[sel]) / nrm),
                                   gkw=float(np.linalg.norm(w * (gkw - exact)[sel]) / nrm)))
                  print(json.dumps(rows[-1]), flush=True)
  json.dump(rows, open("axis_test.json", "w"), indent=1)


if __name__ == '__main__':
    main()
