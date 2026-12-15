"""Read the structured EM registry and compare fluxes on the common GKW grid."""

import numpy as np

from workflows.comparisons.registry import EM_ROOT, records
from workflows.comparisons.rollouts import DATASETS, Rollout, dataset_metrics

LABELS = ("ion_p", "ion_e", "ion_v", "elec_p", "elec_e", "elec_v")


def rollout_cases(registry, stage, root=EM_ROOT):
    """Select the structured archive cases for a report stage."""
    rows = records(registry, root, stage=stage)
    return sorted(rows, key=lambda row: (row["regime"], row["setting"], row["case"]))


def aligned_dataset(case, dataset):
    """Return times, interpolated gyaradax, GKW and labels, or None without overlap."""
    rollout = Rollout(case)
    aligned = rollout.aligned(dataset)
    if aligned is None:
        return None
    sim, ref = aligned
    return rollout.times, sim, ref, LABELS[: sim.shape[1]]


def summary(cases):
    """Keep the original report columns and explicitly record missing comparisons."""
    for case in cases:
        rollout = Rollout(case)
        for dataset in DATASETS:
            row = {key: case[key] for key in ("regime", "setting", "case")}
            aligned = rollout.aligned(dataset)
            if aligned is None:
                yield dict(row, dataset=dataset, points=0, status="missing or no overlap")
                continue
            gy, ref = aligned
            t = rollout.times
            # Disable the standalone script's runaway flags for this descriptive report.
            scores = dataset_metrics(
                gy, ref, times=t, rel_floor=1e-30, abs_threshold=np.inf, explosive_ratio=np.inf
            )
            yield dict(
                row,
                dataset=dataset,
                points=len(t),
                t_start=t[0],
                t_end=t[-1],
                max_gkw=scores["max_abs_ref"],
                max_gyaradax=scores["max_abs_pred"],
                median_rel=scores["median_rel_diff"],
                max_rel=scores["max_rel_diff"],
                log_corr_median=scores["log_amplitude_corr_median"],
                sign_agreement=scores["sign_agreement"],
            )
