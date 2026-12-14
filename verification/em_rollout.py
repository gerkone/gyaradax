"""Read the structured EM registry and compare fluxes on the common GKW grid."""

from pathlib import Path

import numpy as np

from scripts.compare_em_rollouts import (
    DATASETS,
    _dataset_metrics,
    _interp_to_reference_time,
    _load_gkw_table,
    _load_registry,
    _load_rollout_array,
    _select_registry_records,
)

FLUX_FILES = {name: (npy, dat) for name, npy, dat in DATASETS if name != "time"}
LABELS = ("ion_p", "ion_e", "ion_v", "elec_p", "elec_e", "elec_v")


def rollout_cases(registry, stage, root=None):
    """Retain registry paths unless the structured tree was relocated."""
    rows = _select_registry_records(
        _load_registry(registry), cases=None, stage=stage, regime=None, setting=None
    )
    if root is not None:
        for case in rows:
            for code in ("gkw", "gyaradax"):
                case["paths"]["structured"][code] = Path(root) / case["regime"] / code / stage / case["case"]
    return sorted(rows, key=lambda row: (row["regime"], row["setting"], row["case"]))


def aligned_dataset(case, dataset):
    """Return times, interpolated gyaradax, GKW and labels, or None without overlap."""
    paths = case["paths"]["structured"]
    gy_dir, gkw_dir = Path(paths["gyaradax"]), Path(paths["gkw"])
    npy, dat = FLUX_FILES[dataset]
    gy = _load_rollout_array(gy_dir / npy)
    ref = _load_gkw_table(gkw_dir / dat)
    gy_time = _load_rollout_array(gy_dir / "time.npy")
    ref_time = _load_gkw_table(gkw_dir / "time.dat")
    if any(x is None or x.size == 0 for x in (gy, ref, gy_time, ref_time)):
        return None
    for data, time in ((gy, gy_time), (ref, ref_time)):
        if data.ndim != 2 or len(data) != len(time):
            raise ValueError(f"{dataset} rows do not match time grid")
        if not np.isfinite(time[:, 0]).all() or np.any(np.diff(time[:, 0]) <= 0):
            raise ValueError("Expected finite, strictly increasing times")
    sim, ref, info = _interp_to_reference_time(gy, ref, gy_time[:, 0], ref_time[:, 0])
    if not len(sim):
        return None
    return info["_slope_x"], sim, ref, LABELS[:sim.shape[1]]


def summary(cases):
    """Keep the original report columns and explicitly record missing comparisons."""
    for case in cases:
        for dataset in FLUX_FILES:
            row = {key: case[key] for key in ("regime", "setting", "case")}
            aligned = aligned_dataset(case, dataset)
            if aligned is None:
                yield dict(row, dataset=dataset, points=0, status="missing or no overlap")
                continue
            t, gy, ref, _ = aligned
            # Disable the standalone script's runaway flags for this descriptive report.
            scores = _dataset_metrics(gy, ref, rel_floor=1e-30, abs_threshold=np.inf, explosive_ratio=np.inf)
            yield dict(
                row, dataset=dataset, points=len(t), t_start=t[0], t_end=t[-1],
                max_gkw=scores["max_abs_ref"], max_gyaradax=scores["max_abs_pred"],
                median_rel=scores["median_rel_diff"], max_rel=scores["max_rel_diff"],
                log_corr_median=scores["log_amplitude_corr_median"],
                sign_agreement=scores["sign_agreement"],
            )
