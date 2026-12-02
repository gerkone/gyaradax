"""Verify stage replay and score the signed zonal potential budget."""
import argparse
import csv
from pathlib import Path

import numpy as np


def score(folder, coarse_archive, fine_archive, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    records = []
    for row, ns in enumerate((48, 96)):
        def load(nv, mode):
            with np.load(folder/f"s{ns}-v{nv}-{mode}.npz") as d:
                np.testing.assert_array_equal(d["t"], np.arange(801)/8)
                return d["values"]

        ref = load(320, "drive")
        same = load(320, "replay")
        replay = load(160, "replay")
        refinements = {nv: load(nv, "replay") for nv in (640, 1280)}
        t = np.arange(801)/8

        def archived(path):
            with np.load(path) as d:
                np.testing.assert_array_equal(t, d["t"][:len(t)])
                return d["y"][:len(t)]

        coarse = archived(coarse_archive/("off-long-True" + ("-s96" if ns == 96 else "") + ".npz"))
        fine = archived(fine_archive/f"off-long-True-v320-s{ns}-t200.npz")
        nc, nf = replay[0, 0], ref[0, 0]
        np.testing.assert_allclose(same/nf, ref/nf, atol=1e-10, rtol=0)
        np.testing.assert_allclose(ref[:, 0]/nf, fine, atol=1e-10, rtol=0)
        error = coarse-fine
        sampling = ref[:, 1]/nc - ref[:, 0]/nf
        kinetic = (replay[:, 0]-ref[:, 1])/nc
        feedback = coarse - replay[:, 0]/nc
        np.testing.assert_allclose(sampling+kinetic+feedback, error, atol=1e-10, rtol=0)
        pitch = ((replay[:, 2:]-ref[:, 2:])/nc).T
        np.testing.assert_allclose(pitch.sum(axis=0), kinetic, atol=1e-10, rtol=0)
        print(ns, "same-grid replay max", np.max(abs((same-ref)/nf)),
              "archive max", np.max(abs(ref[:, 0]/nf-fine)), "launch norm ratio", nc/nf,
              "budget closure max", np.max(abs(sampling+kinetic+feedback-error)))
        names = ["deep trapped", "barely trapped", "barely passing", "passing", "far passing"]
        with np.load(folder/f"s{ns}-v1280-replay.npz") as data:
            alias = data["first_alias"].ravel()/nf
            passing_alias = data["far_passing_alias"].ravel()/nf
        sampling_traces = {320: sampling}
        for nv, higher in refinements.items():
            sampling_traces[nv] = higher[:, 1]/nc - higher[:, 0]/nf
        comparisons = [(name, x, "grid", error) for name, x in
                       [("grid", error), ("sampling", sampling), ("kinetic", kinetic), ("feedback", feedback)]]
        comparisons.extend((name, x, "kinetic", kinetic) for name, x in zip(names, pitch))
        for nv, higher in refinements.items():
            kinetic_high = (replay[:, 0]-higher[:, 1])/nc
            fine_change = higher[:, 0]/nf - fine
            terms = [("sampling", sampling_traces[nv]), ("kinetic", kinetic_high),
                     ("fine evolution", fine_change)]
            np.testing.assert_allclose(sampling_traces[nv] + kinetic_high + fine_change + feedback,
                                       error, atol=1e-10, rtol=0)
            comparisons.extend((f"{nv} {name}", x, "grid", error) for name, x in terms)
            high_pitch = ((replay[:, 2:]-higher[:, 2:])/nc).T
            np.testing.assert_allclose(high_pitch.sum(axis=0), kinetic_high, atol=1e-10, rtol=0)
            comparisons.extend((f"{nv} {name}", x, f"{nv} kinetic", kinetic_high)
                               for name, x in zip(names, high_pitch))
        sampled = sampling_traces[1280]
        comparisons.extend([("first alias", alias, "1280 sampling", sampled),
                            ("sampling minus first alias", sampled-alias, "1280 sampling", sampled),
                            ("far passing first alias", passing_alias, "first alias", alias),
                            ("640 vs 1280 sampling", sampling_traces[640], "1280 sampling", sampled)])
        for start, end in [(40, 60), (60, 80), (80, 100), (40, 100)]:
            k = (start <= t) & (t <= end)
            for name, x, reference, target in comparisons:
                y, e = x[k], target[k]
                inner = np.vdot(e, y).real
                records.append((ns, start, end, name, reference, np.mean(abs(y)**2)**.5,
                                inner/np.vdot(e, e).real, inner/(np.linalg.norm(e)*np.linalg.norm(y))))
        left, right = axes[row]
        for nv, x in sampling_traces.items():
            left.plot(t[640:], x[640:].real, label=f"{nv} velocities", lw=1.2)
        left.plot(t[640:], alias[640:].real, "--", color="black", label="first alias, 1280", lw=1)
        right.plot(t[640:], (kinetic+sampling)[640:].real, label="fixed-field response", lw=1.1)
        right.plot(t[640:], feedback[640:].real, label="feedback", lw=1.1)
        right.plot(t[640:], error[640:].real, label="observed", color="black", lw=1.2)
        for ax in axes[row]:
            ax.set_xlim(80, 100)
            ax.set_ylabel(fr"$N_\theta={ns}$" + "\nnormalized potential")
            ax.legend(loc="upper left", fontsize=8)
            ax.grid(alpha=.2)
    axes[0, 0].set_title("Sampling the same distribution on 160 nodes")
    axes[0, 1].set_title("160 versus 320 velocities")
    for ax in axes[-1]:
        ax.set_xlabel(r"time $R/v_{thi}$")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=160)
    with output.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["ntheta", "start", "end", "term", "reference", "rms", "signed_projection", "cosine"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "coarse_archive", "fine_archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.folder, args.coarse_archive, args.fine_archive, args.output)
