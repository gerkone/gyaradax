"""Compact table of t1_stage_energy.jsonl, with the RK4 cap of the energy-norm rectangle. Usage: show_t1.py FILE"""
import json, sys
import numpy as np


def rk4(z):
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


def rectangle_cap(omega, damp, growth=0.0):
    """Largest h with |R(hz)| <= 1 on the rectangle -damp <= Re z <= growth, |Im z| <= omega."""
    u = np.linspace(0, 1, 2001)
    edge = np.concatenate([-damp + 1j * omega * u, -damp * u + 1j * omega, max(growth, 0) + 1j * omega * u])
    lo, hi = 0.0, 4.0 / max(omega, damp)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.abs(rk4(mid * edge)).max() <= 1 + 1e-12 else (lo, mid)
    return lo


cols = ["n", "open_faces", "max_real_over_radius", "spectral_radius", "E_herm_err", "E_min_eig_over_max",
        "energy_rate_max_eig_over_scale", "omega_max", "damping_max", "energy_norm_L", "true_first_crossing",
        "probe_cap_over_crossing", "halfdisk_over_crossing", "cap_norm_over_crossing", "rect", "rk4_norm_at_probe_cap",
        "rk4_maxpow_at_probe_cap", "rk4_norm_at_normcap"]
short = ["n", "faces", "maxRe/rho", "rho", "Eherm", "Emin/max", "dW max", "omega", "damp", "|L|_E", "h_cross",
         "probe/x", "hdisk/x", "norm/x", "rect/x", "|R|@probe", "maxpow", "|R|@norm"]
print("%-7s %-34s %4s %2s " % ("scheme", "case", "shat", "iy") + " ".join("%9s" % s for s in short))
for l in open(sys.argv[1]):
    d = json.loads(l)
    if "omega_max" in d:
        d["rect"] = rectangle_cap(d["omega_max"], d["damping_max"]) / d["true_first_crossing"]
    print("%-7s %-34s %4.1f %2d " % (d["scheme"], d["case"][:34], d["shat"], d["iy"])
          + " ".join(("%9.2e" % d[c]) if c in d else "%9s" % "-" for c in cols))
