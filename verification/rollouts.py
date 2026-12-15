"""Common GKW registry, trace loading and EM rollout measurements."""

import json
import math
import os
import re
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np

EM_ROOT = Path(os.getenv("GYARADAX_EM_ROOT", Path(__file__).resolve().parents[2] / "em_validation"))
DATASETS = (
    ("fluxes", "fluxes.npy", "fluxes.dat"),
    ("fluxes_em", "fluxes_em.npy", "fluxes_em.dat"),
    ("fluxes_bpar", "fluxes_bpar.npy", "fluxes_bpar.dat"),
)


def gkw_control(case_dir: Path) -> dict[str, Any]:
    from gyaradax.io.gkw import parse_input_dat

    control = parse_input_dat(str(case_dir / "input.dat")).get("control", {})
    return control if isinstance(control, dict) else {}


def normalization_disabled(control: dict[str, Any]) -> bool:
    return control.get("normalized") is False and control.get("normalize_per_toroidal_mode") is False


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


def structured_paths(root, regime, stage, case):
    base = Path(root) / regime
    return {
        "gkw": base / "gkw" / stage / case,
        "gyaradax": base / "gyaradax" / stage / case,
        "rollout_comparison": base / "comparisons" / "rollouts" / f"{case}.json",
    }


def load_registry(path: Path, root: Path) -> dict[str, Any]:
    """Resolve the structured archive uniformly for generation, comparison and reports."""
    registry = json.loads(path.read_text(encoding="utf-8"))
    for record in registry["cases"]:
        record["paths"]["structured"] = structured_paths(
            root, record["regime"], record["stage"], record["case"]
        )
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


def _time_vector(arr: np.ndarray) -> np.ndarray:
    t = np.asarray(arr, dtype=float)
    if t.ndim == 2:
        t = t[:, 0]
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite, strictly increasing times")
    return t


def time_grid_metrics(pred_time: np.ndarray, ref_time: np.ndarray) -> dict[str, Any]:
    pred_vec = _time_vector(pred_time)
    ref_vec = _time_vector(ref_time)
    common_start = max(float(np.nanmin(pred_vec)), float(np.nanmin(ref_vec)))
    common_end = min(float(np.nanmax(pred_vec)), float(np.nanmax(ref_vec)))
    return {
        "pred_rows": int(pred_vec.shape[0]),
        "ref_rows": int(ref_vec.shape[0]),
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
    pred_vec = _time_vector(pred_time)
    ref_vec = _time_vector(ref_time)
    for data, t in ((pred, pred_vec), (ref, ref_vec)):
        if data.ndim != 2 or len(data) != len(t):
            raise ValueError("Flux rows do not match time grid")
    if pred.shape[1] != ref.shape[1]:
        raise ValueError("Flux channel counts differ")
    common_start = max(pred_vec[0], ref_vec[0])
    common_end = min(pred_vec[-1], ref_vec[-1])
    target_mask = (ref_vec >= common_start) & (ref_vec <= common_end)
    target_time = ref_vec[target_mask]
    ref_common = ref[target_mask]
    pred_common = np.column_stack([np.interp(target_time, pred_vec, column) for column in pred.T])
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
    if pred.ndim != 2 or pred.shape != ref.shape:
        raise ValueError("Expected aligned flux tables")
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
