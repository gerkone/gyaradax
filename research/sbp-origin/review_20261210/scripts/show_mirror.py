"""Compare mirror_origin.py time traces (m = 1 projection of phi at the origin) between closures.

Usage: show_mirror.py DIR. Reports the rms difference to native over the run, relative to the rms of native.
"""
import glob, json, os, sys
import numpy as np
d = sys.argv[1]
runs = {}
for f in sorted(glob.glob(os.path.join(d, "mirror-*.npz"))):
    tag = os.path.basename(f)[7:-4]
    scheme, ns, nv, nmu = tag.rsplit("-", 3)
    z = np.load(f)
    runs[(scheme, int(ns), int(nv), int(nmu))] = (z["t"], z["phi_m"])
out = []
for (scheme, ns, nv, nmu), (t, y) in runs.items():
    ref = runs.get(("native", ns, nv, nmu))
    row = dict(scheme=scheme, ns=ns, nvpar=nv, nmu=nmu, t_end=float(t[-1]),
               m1_rms=float(np.sqrt(np.mean(np.abs(y[:, 1]) ** 2))), m1_final_over_initial=float(abs(y[-1, 1]) / abs(y[0, 1])),
               m0_max_over_m1_initial=float(np.abs(y[:, 0]).max() / abs(y[0, 1])))
    if ref is not None and scheme != "native":
        n = min(len(t), len(ref[0]))
        for m in (1, 2):
            row[f"m{m}_rms_diff_to_native_same_grid"] = float(
                np.sqrt(np.mean(np.abs(y[:n, m] - ref[1][:n, m]) ** 2)) / np.sqrt(np.mean(np.abs(ref[1][:n, 1]) ** 2)))
        for lo, hi in ((0, 10), (10, 30), (30, 60)):
            sel = (t[:n] >= lo) & (t[:n] <= hi)
            row[f"m1_diff_t{lo}_{hi}"] = float(np.sqrt(np.mean(np.abs(y[:n, 1] - ref[1][:n, 1])[sel] ** 2))
                                               / np.sqrt(np.mean(np.abs(ref[1][:n, 1]) ** 2)))
    fine = runs.get(("native", 32, 64, 16))
    if fine is not None and (ns, nv, nmu) != (32, 64, 16):
        n = min(len(t), len(fine[0]))
        row["m1_rms_diff_to_native_fine"] = float(np.sqrt(np.mean(np.abs(y[:n, 1] - fine[1][:n, 1]) ** 2))
                                                  / np.sqrt(np.mean(np.abs(fine[1][:n, 1]) ** 2)))
    out.append(row)
    print(json.dumps(row))
