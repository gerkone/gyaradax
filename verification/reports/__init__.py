"""Read-only reports of the four-code analytical campaign in GKW units."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from verification import common as cm


def load(group, code, case, tag="", **required):
    """Missing files are incomplete evidence. Never substitute a different run."""
    path = Path(cm.cache_path(group, f"{code.lower()}_{case}{tag}.npz"))
    if not path.exists():
        return None
    data = cm.load_npz(path)
    meta = data.get("meta", {})
    if str(meta.get("code")).lower() != code.lower() or any(
        meta.get(k) != v for k, v in required.items()
    ):
        raise ValueError(f"{path}: incompatible code or metadata, expected {code} {required}")
    if "y" in data:
        for i, raw in enumerate(data["y"]):
            t, _ = cm.trace(data, i)
            if (len(t) < 2 or not np.isnan(raw[len(t):]).all() or
                    not np.all(np.diff(t) > 0)):
                raise ValueError(f"{path}: invalid samples at point {i}")
            if case in ("k1", "k1kx", "e1", "z4") and not np.allclose(
                np.diff(t), t[1] - t[0], rtol=1e-5
            ):
                raise ValueError(f"{path}: matrix pencil requires uniform sampling")
    return data


@dataclass(frozen=True)
class Score:
    code: str
    point: str
    value: float | None
    reference: float
    tolerance: float
    judged: bool = True

    @property
    def error(self):
        if self.value is None or not self.reference or not np.isfinite(self.reference):
            return np.nan
        return (self.value - self.reference) / abs(self.reference)

    @property
    def verdict(self):
        if self.value is None or not np.isfinite(self.value):
            return "incomplete"
        if not self.judged:
            return "diagnostic"
        if not np.isfinite(self.error):
            return "incomplete"
        return "pass" if abs(self.error) <= self.tolerance else "FAIL"


def display(rows):
    print(f"{'code':9} {'point':30} {'value':>12} {'theory':>12} {'error':>10} {'tol':>8}  verdict")
    for row in rows:
        value = "—" if row.value is None else f"{row.value:.6g}"
        print(f"{row.code:9} {row.point:30} {value:>12} {row.reference:12.6g} "
              f"{row.error:10.3%} {row.tolerance:8.2%}  {row.verdict}")


def summary(tables):
    """Compute counts and cross-code gaps before rounding for display."""
    lines = ["case | code | pass | fail | incomplete | diagnostic | largest judged error"]
    for case, rows in tables.items():
        errors = {}
        for code in cm.CODES:
            selected = [r for r in rows if r.code == code]
            if not selected:
                continue
            counts = [r.verdict for r in selected]
            worst = max((r for r in selected if r.verdict in ("pass", "FAIL")),
                        key=lambda r: abs(r.error), default=None)
            errors[code] = {r.point: r.error for r in selected if np.isfinite(r.error)}
            peak = f"{worst.error:+.3%} ({worst.point})" if worst else "—"
            lines.append(f"{case} | {code} | {counts.count('pass')} | {counts.count('FAIL')} | "
                         f"{counts.count('incomplete')} | {counts.count('diagnostic')} | {peak}")
        a, b = errors.get("gyaradax", {}), errors.get("GKW", {})
        points = a.keys() & b.keys()
        if points:
            gap = max(abs(a[p] - b[p]) for p in points)
            lines.append(f"{case} max gyaradax/GKW gap {100 * gap:.3f} percentage points "
                         f"over {len(points)} shared points (including diagnostics)")
    return "\n".join(lines)


def convergence(case, base, fine, keys, measure, points=None):
    """Match physical coordinates, including both epsilon and nu for C1."""
    lines = []
    for code, b in base.items():
        f = fine.get(code)
        if b is None or f is None:
            lines.append(f"{code} {case} incomplete grid pair")
            continue
        matched = False
        for i, v in enumerate(f[keys[0]]):
            if points is not None and not np.any(np.isclose(points, v)):
                continue
            indices = np.flatnonzero(np.logical_and.reduce([np.isclose(b[k], f[k][i]) for k in keys]))
            if not len(indices):
                continue
            matched = True
            x, y = (np.asarray(measure(d, j, code)) for d, j in ((b, indices[0]), (f, i)))
            with np.errstate(divide="ignore", invalid="ignore"):
                diff = (y - x) / abs(x)
            label = " ".join(f"{k}={f[k][i]:g}" for k in keys)
            lines.append(f"{code} {case} {label} base {x.round(6)} fine {y.round(6)} "
                         f"relative change {diff.round(5)} grid {f['meta'].get('grid')}")
        if not matched:
            lines.append(f"{code} {case} no matched points")
    return lines
