"""Common GKW registry, trace loading and EM rollout measurements."""

import json
import math
import re
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np

DATASETS = (
    ("time", "time.npy", "time.dat"),
    ("fluxes", "fluxes.npy", "fluxes.dat"),
    ("fluxes_em", "fluxes_em.npy", "fluxes_em.dat"),
    ("fluxes_bpar", "fluxes_bpar.npy", "fluxes_bpar.dat"),
)


def load_gkw_table(path: Path) -> np.ndarray | None:
    """Load a GKW ASCII table with robust one-column and exponent handling."""
    if not path.exists():
        return None
    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_lines:
        return None
    text = "\n".join(raw_lines)
    # GKW es13.5 overflows three-digit exponents as e.g. 1.14010+100.
    text = re.sub(r"(?<=[0-9.])([+-][0-9]{2,})(?=\s|$)", r"E\1", text)
    arr = np.asarray(np.loadtxt(StringIO(text)))
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        if len(raw_lines) == 1:
            return arr.reshape(1, -1)
        return arr.reshape(-1, 1)
    return arr


def load_rollout_array(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    arr = np.load(path)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return np.asarray(arr)


def load_registry(path: Path, root: Path | None) -> dict[str, Any]:
    """Resolve structured paths relative to a relocated archive when specified."""
    registry = json.loads(path.read_text(encoding="utf-8"))
    if root is not None:
        for record in registry["cases"]:
            base = Path(root) / record["regime"]
            name = record["case"]
            paths = record["paths"]["structured"]
            for code in ("gkw", "gyaradax"):
                paths[code] = base / code / record["stage"] / name
            paths["rollout_comparison"] = base / "comparisons" / "rollouts" / f"{name}.json"
    return registry


def select_registry_records(
    registry: dict[str, Any],
    *,
    cases: list[str] | None,
    regime: str | None,
    stage: str | None,
    setting: str | None,
) -> list[dict[str, Any]]:
    requested = set(cases or [])
    records: list[dict[str, Any]] = []
    for record in registry.get("cases", []):
        if requested and record.get("case") not in requested:
            continue
        if regime is not None and record.get("regime") != regime:
            continue
        if stage is not None and record.get("stage") != stage:
            continue
        if setting is not None and record.get("setting") != setting:
            continue
        if not requested and record.get("stage") == "source":
            continue
        records.append(record)
    if requested:
        matched = {record["case"] for record in records}
        missing = sorted(requested - matched)
        if missing:
            raise FileNotFoundError("missing registry cases: " + ", ".join(missing))
    return records


def _as_2d_common(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred2 = np.atleast_2d(pred)
    ref2 = np.atleast_2d(ref)
    if pred2.shape[0] == 1 and pred.ndim == 1:
        pred2 = pred.reshape(-1, 1)
    if ref2.shape[0] == 1 and ref.ndim == 1:
        ref2 = ref.reshape(-1, 1)
    rows = min(pred2.shape[0], ref2.shape[0])
    cols = min(pred2.shape[1], ref2.shape[1])
    return pred2[:rows, :cols], ref2[:rows, :cols]


def _time_vector(arr: np.ndarray) -> np.ndarray:
    """Return a 1D physical-time vector from a robustly loaded time table."""
    arr2 = np.asarray(arr)
    if arr2.ndim == 1:
        return arr2.astype(float)
    if arr2.size == 0:
        return np.asarray([], dtype=float)
    if arr2.shape[0] == 1 and arr2.shape[1] > 1:
        # single-line GKW time.dat: the whole series lives in one row, so
        # taking column 0 would collapse it to a single time point.
        return arr2.reshape(-1).astype(float)
    return arr2[:, 0].astype(float)


def time_grid_metrics(pred_time: np.ndarray, ref_time: np.ndarray) -> dict[str, Any]:
    pred_vec = _time_vector(pred_time)
    ref_vec = _time_vector(ref_time)
    rows = min(pred_vec.shape[0], ref_vec.shape[0])
    row_diff = pred_vec[:rows] - ref_vec[:rows]
    finite = np.isfinite(row_diff)
    common_start = max(float(np.nanmin(pred_vec)), float(np.nanmin(ref_vec)))
    common_end = min(float(np.nanmax(pred_vec)), float(np.nanmax(ref_vec)))
    return {
        "pred_rows": int(pred_vec.shape[0]),
        "ref_rows": int(ref_vec.shape[0]),
        "row_pairs": int(rows),
        "row_max_abs_mismatch": float(np.nanmax(np.abs(row_diff[finite])))
        if np.any(finite)
        else None,
        "row_median_abs_mismatch": float(np.nanmedian(np.abs(row_diff[finite])))
        if np.any(finite)
        else None,
        "common_time_start": common_start,
        "common_time_end": common_end,
        "common_time_valid": bool(common_start <= common_end),
    }


def interp_to_reference_time(
    pred: np.ndarray,
    ref: np.ndarray,
    pred_time: np.ndarray,
    ref_time: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Interpolate gyaradax values to GKW reference times on the common interval."""
    pred2 = np.atleast_2d(pred)
    ref2 = np.atleast_2d(ref)
    if pred2.shape[0] == 1 and pred.ndim == 1:
        pred2 = pred.reshape(-1, 1)
    if ref2.shape[0] == 1 and ref.ndim == 1:
        ref2 = ref.reshape(-1, 1)
    pred_vec = _time_vector(pred_time)
    ref_vec = _time_vector(ref_time)
    pred_rows = min(pred2.shape[0], pred_vec.shape[0])
    ref_rows = min(ref2.shape[0], ref_vec.shape[0])
    pred2 = pred2[:pred_rows]
    pred_vec = pred_vec[:pred_rows]
    ref2 = ref2[:ref_rows]
    ref_vec = ref_vec[:ref_rows]
    cols = min(pred2.shape[1], ref2.shape[1])
    pred2 = pred2[:, :cols]
    ref2 = ref2[:, :cols]
    common_start = max(float(np.nanmin(pred_vec)), float(np.nanmin(ref_vec)))
    common_end = min(float(np.nanmax(pred_vec)), float(np.nanmax(ref_vec)))
    tol = 1e-12 * max(1.0, abs(common_start), abs(common_end))
    target_mask = (
        np.isfinite(ref_vec) & (ref_vec >= common_start - tol) & (ref_vec <= common_end + tol)
    )
    target_time = ref_vec[target_mask]
    ref_common = ref2[target_mask]
    pred_common = np.empty((target_time.shape[0], cols), dtype=float)
    for col in range(cols):
        source_mask = np.isfinite(pred_vec) & np.isfinite(pred2[:, col])
        source_time = pred_vec[source_mask]
        source_values = pred2[source_mask, col]
        if target_time.shape[0] == 0:
            pred_common[:, col] = np.nan
            continue
        if source_time.shape[0] == 1:
            close = np.abs(target_time - source_time[0]) <= tol
            pred_common[:, col] = np.where(close, source_values[0], np.nan)
            continue
        if source_time.shape[0] < 2:
            pred_common[:, col] = np.nan
            continue
        order = np.argsort(source_time)
        source_time = source_time[order]
        source_values = source_values[order]
        unique_time, unique_indices = np.unique(source_time, return_index=True)
        unique_values = source_values[unique_indices]
        if unique_time.shape[0] < 2:
            pred_common[:, col] = np.nan
            continue
        pred_common[:, col] = np.interp(target_time, unique_time, unique_values)
    info = {
        "alignment": "time",
        "interpolation": "gyaradax_to_gkw_time_linear_value",
        "target": "gkw_time",
        "points_compared": int(target_time.shape[0]),
        "common_time_start": common_start,
        "common_time_end": common_end,
        "_slope_x": target_time,
    }
    return pred_common, ref_common, info


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2:
        return None
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _log_slope(
    values: np.ndarray, floor: float, x_values: np.ndarray | None = None
) -> float | None:
    amp = np.abs(values)
    if x_values is None:
        x = np.arange(values.shape[0], dtype=float)
    else:
        x = np.asarray(x_values, dtype=np.float64)
        if x.shape[0] != values.shape[0]:
            return None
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
    alignment_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    original_pred_shape = list((pred.shape[0], 1) if pred.ndim == 1 else np.atleast_2d(pred).shape)
    original_ref_shape = list((ref.shape[0], 1) if ref.ndim == 1 else np.atleast_2d(ref).shape)
    pred, ref = _as_2d_common(pred, ref)
    compared_shape = list(pred.shape)
    diff = pred - ref
    finite = np.isfinite(pred) & np.isfinite(ref)
    denom = np.maximum(np.abs(ref), rel_floor)
    rel = np.abs(diff) / denom
    finite_rel = rel[finite]

    log_corrs: list[float] = []
    slope_ratios: list[float] = []
    slope_x = None if alignment_info is None else alignment_info.get("_slope_x")
    for col in range(pred.shape[1]):
        p_amp = np.abs(pred[:, col])
        r_amp = np.abs(ref[:, col])
        mask = np.isfinite(p_amp) & np.isfinite(r_amp) & (p_amp > rel_floor) & (r_amp > rel_floor)
        if int(np.sum(mask)) >= 3:
            corr = _safe_corr(np.log(p_amp[mask]), np.log(r_amp[mask]))
            if corr is not None:
                log_corrs.append(corr)
        p_slope = _log_slope(pred[:, col], rel_floor, slope_x)
        r_slope = _log_slope(ref[:, col], rel_floor, slope_x)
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
        "shape_pred": original_pred_shape,
        "shape_ref": original_ref_shape,
        "shape_compared": compared_shape,
        "truncated_to_common_shape": original_pred_shape != compared_shape
        or original_ref_shape != compared_shape,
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
    if alignment_info is not None:
        result["alignment"] = {k: v for k, v in alignment_info.items() if not k.startswith("_")}
    return result
