"""Common GKW registry, trace loading and EM rollout measurements."""

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from gyaradax.io.gkw import load_gkw_table, run_inputs

DATASETS = ("fluxes", "fluxes_em", "fluxes_bpar")


def em_inputs(case_dir, normalization="auto", **overrides):
    """Keep the original sampling period when disabling linear-window normalization."""
    geometry, params, control = run_inputs(case_dir, **overrides)
    disabled = (
        control.get("normalized") is False and control.get("normalize_per_toroidal_mode") is False
    )
    suppress = normalization == "always" or (normalization == "auto" and disabled)
    window = int(params.naverage)
    if suppress:
        params = replace(params, naverage=10**9)
    return (
        geometry,
        params,
        dict(
            ntime=int(control.get("ntime", 1)),
            original_naverage=window,
            normalization_disabled_by_gkw=disabled,
            normalization_disabled_for_gyaradax=suppress,
        ),
    )


def checkpoint_row(directory, time):
    """Find a diagnostic sample at the dump time. Never silently substitute a different row."""
    times = load_gkw_table(Path(directory) / "time.dat", optional=True)
    if times is None:
        return None
    matches = np.flatnonzero(np.isclose(times[:, 0], time, rtol=1e-10, atol=1e-10))
    if len(matches) != 1:
        raise ValueError(f"Expected one GKW time row for dump at {time}, found {len(matches)}")
    return int(matches[0])


def format_metric(value, precision=3):
    return "n/a" if value is None else f"{float(value):.{precision}e}"


def flux_channels(solver, df, es_fluxes) -> dict[str, np.ndarray]:
    """Flatten the solver fluxes and keep magnetic channels separate as in GKW."""
    from gyaradax.diagnostics.fluxes import calculate_em_fluxes
    from gyaradax.operators.fields import _compute_fields, g_to_f

    geometry, params, pre = solver.geometry, solver.params, solver.pre
    result = {"es": np.asarray(es_fluxes).reshape(-1)}
    if params.physics.nlapar or params.physics.nlbpar:
        _, apar, bpar = _compute_fields(df, geometry, params, pre)
        f = g_to_f(df, apar, params, pre)
        if apar is not None:
            flutter = calculate_em_fluxes(geometry, f, apar, params, pre=pre)
            result["em"] = np.asarray(flutter).reshape(-1)
        if bpar is not None:
            compression = calculate_em_fluxes(geometry, f, None, params, bpar, pre)
            result["bpar"] = np.asarray(compression).reshape(-1)
    return result


def load_rollout_array(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    arr = np.load(path)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return np.asarray(arr)


def _time_vector(arr: np.ndarray) -> np.ndarray:
    t = np.asarray(arr, dtype=float)
    if t.ndim == 2:
        t = t[:, 0]
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite, strictly increasing times")
    return t


class Rollout:
    """Load each clock once and interpolate only onto observed GKW times."""

    def __init__(self, case):
        self.gy = case["paths"]["gyaradax"]
        self.gkw = case["paths"]["gkw"]
        self.missing = []
        self.grid = None
        pred = load_rollout_array(self.gy / "time.npy")
        ref = load_gkw_table(self.gkw / "time.dat", optional=True)
        if pred is None or ref is None:
            return
        self.pred, self.ref = _time_vector(pred), _time_vector(ref)
        # Repeated RK additions and decimal file output can differ by a few ULPs.
        # Snap interval endpoints only. No extrapolation across different physical times.
        lo, hi = self.pred[0], self.pred[-1]
        lower = self.ref >= lo - 8 * abs(np.spacing(lo))
        upper = self.ref <= hi + 8 * abs(np.spacing(hi))
        self.mask = lower & upper
        self.times = self.ref[self.mask]
        start, end = max(lo, self.ref[0]), min(hi, self.ref[-1])
        if self.times.size:
            start, end = min(start, self.times[0]), max(end, self.times[-1])
        self.grid = dict(
            pred_rows=len(self.pred),
            ref_rows=len(self.ref),
            common_time_start=start,
            common_time_end=end,
            common_time_valid=bool(start <= end),
        )

    def aligned(self, name):
        pred = load_rollout_array(self.gy / f"{name}.npy")
        ref = load_gkw_table(self.gkw / f"{name}.dat", optional=True)
        if pred is None and ref is None:
            return None
        if pred is None or ref is None or self.grid is None or not self.times.size:
            self.missing.append(name)
            return None
        for data, t in ((pred, self.pred), (ref, self.ref)):
            if data.ndim != 2 or len(data) != len(t):
                raise ValueError("Flux rows do not match time grid")
        if pred.shape[1] != ref.shape[1]:
            raise ValueError("Flux channel counts differ")
        sim = np.column_stack([np.interp(self.times, self.pred, column) for column in pred.T])
        return sim, ref[self.mask]


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2:
        return None
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _log_slope(values: np.ndarray, floor: float, x_values: np.ndarray) -> float | None:
    amp = np.abs(values)
    x = x_values
    mask = np.isfinite(amp) & np.isfinite(x) & (amp > floor)
    if int(np.sum(mask)) < 3:
        return None
    idx = x[mask]
    logs = np.log(amp[mask])
    if float(np.std(logs)) == 0.0:
        return 0.0
    if float(np.std(idx)) == 0.0:
        return None
    return float(np.polyfit(idx, logs, 1)[0])


def _onset_window(
    arr: np.ndarray,
    *,
    abs_threshold: float,
    explosive_ratio: float,
    floor: float,
) -> dict[str, Any]:
    if arr.size == 0:
        return {"window": None, "reason": "empty"}
    per_row = np.max(np.abs(arr), axis=1)
    for i, value in enumerate(per_row):
        if not math.isfinite(float(value)):
            return {"window": i, "reason": "nonfinite", "value": float(value)}
        if float(value) > abs_threshold:
            return {"window": i, "reason": "abs_threshold", "value": float(value)}
        if i >= 5:
            recent = per_row[i - 5 : i + 1]
            baseline = max(float(np.median(per_row[: min(3, i)])), floor)
            monotone = bool(np.all(np.diff(recent) >= 0.0))
            if monotone and float(value) / baseline > explosive_ratio:
                return {
                    "window": i,
                    "reason": "monotone_explosive_growth",
                    "value": float(value),
                    "baseline": baseline,
                    "ratio": float(value) / baseline,
                }
    return {"window": None, "reason": "none", "value": float(per_row[-1])}


def dataset_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    abs_threshold: float,
    explosive_ratio: float,
    rel_floor: float,
    times: np.ndarray,
) -> dict[str, Any]:
    if pred.ndim != 2 or pred.shape != ref.shape:
        raise ValueError("Expected aligned flux tables")
    diff = pred - ref
    finite = np.isfinite(pred) & np.isfinite(ref)
    denom = np.maximum(np.abs(ref), rel_floor)
    rel = np.abs(diff) / denom
    finite_rel = rel[finite]

    log_corrs: list[float] = []
    slope_ratios: list[float] = []
    for col in range(pred.shape[1]):
        p_amp = np.abs(pred[:, col])
        r_amp = np.abs(ref[:, col])
        mask = np.isfinite(p_amp) & np.isfinite(r_amp) & (p_amp > rel_floor) & (r_amp > rel_floor)
        if int(np.sum(mask)) >= 3:
            corr = _safe_corr(np.log(p_amp[mask]), np.log(r_amp[mask]))
            if corr is not None:
                log_corrs.append(corr)
        p_slope = _log_slope(pred[:, col], rel_floor, times)
        r_slope = _log_slope(ref[:, col], rel_floor, times)
        if p_slope is not None and r_slope is not None and abs(r_slope) > 1e-14:
            slope_ratios.append(float(p_slope / r_slope))

    sign_mask = finite & (np.abs(pred) > rel_floor) & (np.abs(ref) > rel_floor)
    if int(np.sum(sign_mask)):
        sign_agreement = float(np.mean(np.sign(pred[sign_mask]) == np.sign(ref[sign_mask])))
    else:
        sign_agreement = None

    pred_onset = _onset_window(
        pred, abs_threshold=abs_threshold, explosive_ratio=explosive_ratio, floor=rel_floor
    )
    ref_onset = _onset_window(
        ref, abs_threshold=abs_threshold, explosive_ratio=explosive_ratio, floor=rel_floor
    )

    result = {
        "rows_compared": int(pred.shape[0]),
        "cols_compared": int(pred.shape[1]),
        "max_abs_pred": float(np.nanmax(np.abs(pred))) if pred.size else 0.0,
        "max_abs_ref": float(np.nanmax(np.abs(ref))) if ref.size else 0.0,
        "max_abs_diff": float(np.nanmax(np.abs(diff))) if diff.size else 0.0,
        "max_rel_diff": float(np.nanmax(finite_rel)) if finite_rel.size else None,
        "median_rel_diff": float(np.nanmedian(finite_rel)) if finite_rel.size else None,
        "log_amplitude_corr_median": float(np.median(log_corrs)) if log_corrs else None,
        "log_amplitude_corr_min": float(np.min(log_corrs)) if log_corrs else None,
        "log_slope_ratio_median": float(np.median(slope_ratios)) if slope_ratios else None,
        "log_slope_ratio_min": float(np.min(slope_ratios)) if slope_ratios else None,
        "log_slope_ratio_max": float(np.max(slope_ratios)) if slope_ratios else None,
        "sign_agreement": sign_agreement,
        "gyaradax_onset": pred_onset,
        "gkw_onset": ref_onset,
    }
    return result
