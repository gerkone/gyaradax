"""Zonal potential traces of t6_zonal_kx.py: mean over 8 GAM periods ending at several times.

Usage: show_zonal.py DIR
"""
import glob, json, os, sys
import numpy as np
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "rh-*.npz"))):
    scheme, ns, nv, nmu = os.path.basename(f)[3:-4].rsplit("-", 3)
    z = np.load(f)
    t, y = z["t"], z["phi"].real
    dt = t[1] - t[0]
    late = t > 20
    spec = np.abs(np.fft.rfft((y[late] - y[late].mean()) * np.hanning(late.sum())))
    period = 1 / np.fft.rfftfreq(late.sum(), dt)[np.argmax(spec[1:]) + 1]
    n = int(round(8 * period / dt))
    means = {"t%d" % t1: round(float(y[int(round(t1 / dt)) - n:int(round(t1 / dt)) + 1].mean()), 4)
             for t1 in range(40, int(round(t[-1])) + 1, 40)}
    rows.append(dict(scheme=scheme, ns=int(ns), nvpar=int(nv), nmu=int(nmu), dt=float(dt), gam_period=round(float(period), 3),
                     mean_8_periods_to=means, gam_amplitude_late=round(float(np.sqrt(2) * y[-n:].std()), 4)))
for r in sorted(rows, key=lambda r: (r["ns"], r["scheme"])):
    print(json.dumps(r))
q, eps = 1.4, 0.19
print(json.dumps(dict(rosenbluth_hinton=1 / (1 + 1.6 * q * q / np.sqrt(eps)))))
