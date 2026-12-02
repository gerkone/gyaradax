"""Score the propagated velocity-grid errors against independent zonal field traces."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def rms(y):
    return np.sqrt(np.mean(abs(y)**2))


def score(folder, coarse_archive, fine_archive, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7), sharex=True)
    records = []
    for ns, (terms, net) in zip((48, 96), axes):
        result = np.load(folder/f"s{ns}-alias-feedback.npz")
        t = result["t"]
        replay = np.load(folder/f"s{ns}-v160-replay.npz")["values"][:, 0]
        nc = replay[0]
        sampled = np.load(folder/f"s{ns}-v1280-replay.npz")["values"][:, 1]
        archived_alias = np.load(folder/f"s{ns}-v1280-replay.npz")["first_alias"].ravel()

        def trace(path):
            with np.load(path) as d:
                np.testing.assert_array_equal(t, d["t"][:len(t)])
                return d["y"][:len(t)]

        coarse = trace(coarse_archive/("off-long-True" + ("-s96" if ns == 96 else "") + ".npz"))
        fine = trace(fine_archive/f"off-long-True-v320-s{ns}-t200.npz")
        observed = coarse - fine
        direct = result["direct"]/nc
        coupled = result["coupled"]/nc
        recovered = result["coarse"]/nc
        np.testing.assert_allclose(direct, archived_alias/nc, rtol=0, atol=1e-10)
        np.testing.assert_allclose(recovered, coarse, rtol=0, atol=1e-9)
        kinetic_direct = result["kinetic_direct"]/nc
        kinetic = result["kinetic"]/nc
        other = result["other_sampling"]/nc
        refinement = result["refined_field"]/nc - fine
        pair = coupled + kinetic
        total = pair + other + refinement
        np.testing.assert_allclose(kinetic_direct, (replay-sampled)/nc, rtol=0, atol=1e-10)
        np.testing.assert_allclose(total, observed, rtol=0, atol=1e-10)
        print(ns, "maximum budget closure error", np.max(abs(total-observed)),
              "maximum control error", np.max(abs(recovered-coarse)))
        for start, end in [(40, 60), (60, 80), (80, 100)]:
            use = (start <= t) & (t <= end)
            comparisons = [("observed", observed), ("direct alias", direct),
                           ("coupled alias", coupled), ("direct kinetic", kinetic_direct),
                           ("coupled kinetic", kinetic), ("alias + kinetic", pair),
                           ("remaining sampling", other), ("refinement", refinement)]
            for label, series in comparisons:
                x = series[use]
                ref = observed[use]
                a = coupled[use]
                dot = np.vdot(ref, x).real
                alias_dot = np.vdot(a, x).real
                records.append((ns, start, end, label, rms(x), rms(ref-x),
                                dot/np.vdot(ref, ref).real, dot/(np.linalg.norm(ref)*np.linalg.norm(x)),
                                alias_dot/np.vdot(a,a).real, alias_dot/(np.linalg.norm(a)*np.linalg.norm(x))))
            a, k = coupled[use], kinetic[use]
            print(ns, start, end, "fraction of alias projection cancelled",
                  -np.vdot(a,k).real/np.vdot(a,a).real, "signed cosine",
                  np.vdot(a,k).real/(np.linalg.norm(a)*np.linalg.norm(k)))
        use = t >= 80
        for axis, traces in [(terms, [("Harmonic 160", coupled), ("Kinetic", kinetic)]),
                             (net, [("Sum of the two", pair), ("Observed", observed),
                                    ("Remaining sampling", other), ("Refinement", refinement)])]:
            for label, series in traces:
                axis.plot(t[use], series[use].real, label=label, lw=1.2)
            axis.grid(alpha=.22)
        terms.set_ylabel(fr"$N_\theta={ns}$" + "\nnormalized potential")
    axes[0, 0].set_title("Propagated contributions")
    axes[0, 1].set_title("Net response and remaining contributions")
    for ax in axes[0]:
        ax.legend(fontsize=8, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel(r"time $R/v_{thi}$")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=160)
    with output.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["ntheta", "start", "end", "term", "rms", "residual_rms", "projection", "cosine",
                         "projection_onto_alias", "cosine_to_alias"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "coarse_archive", "fine_archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.folder, args.coarse_archive, args.fine_archive, args.output)
