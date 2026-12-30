"""Measure a case on several grids and report errors, observed orders and broken identities."""

from itertools import pairwise
from math import log

import numpy as np

from verification.suite import ACCURACY, DIAGNOSTIC, IDENTITY

# largest roundoff error of a normalized exact identity
ROUNDOFF = 1e-10
# an accuracy error must fall by this fraction over the last refinement to count as converging
DECREASE = 0.1


def grids(case, axes, values=None, fixed=None):
    """Return one grid per value of the first axis, scaling the other axes by the same factor."""
    base = {**case.grid, **(fixed or {})}
    if unknown := base.keys() - case.grid.keys() | set(axes) - case.grid.keys():
        raise ValueError(f"{case.name} has no grid axis {', '.join(sorted(unknown))}")
    if values is None:
        if base[axes[0]] is None:
            raise ValueError(f"Give the values of {axes[0]}, which has no default")
        values = [base[axes[0]] * factor for factor in case.factors]
    if any(b <= a for a, b in pairwise(values)):
        raise ValueError("Expected increasing grids")
    out = []
    for value in values:
        grid = dict(base)
        for axis in axes:
            scaled = value if axis == axes[0] else base[axis] * value / base[axes[0]]
            if scaled != int(scaled):
                raise ValueError(f"{axes[0]}={value} gives a fractional {axis}")
            grid[axis] = int(scaled)
        out.append(grid)
    return out


def measure(case, operator, grid, physics):
    """Return reference and measured values on one grid, or the reason for having none."""
    try:
        data = case.run(operator, grid, physics)
        rows = list(case.score(data))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"grid": grid, "unresolved": str(exc) or type(exc).__name__}
    point, reasons = {"grid": grid, "values": {}}, []
    if "dt" in data["meta"]:
        point["dt"] = float(data["meta"]["dt"])
    for row in rows:
        pair = [float(row.get(key, np.nan)) for key in ("reference", "measured")]
        if np.isfinite(pair).all():
            point["values"][row["observable"]] = pair
        else:
            reasons.append(f"{row['observable']}: {row.get('unresolved', 'nonfinite')}")
    if reasons:
        point["unresolved"] = ", ".join(reasons)
    return point


def order(errors, ratio):
    """Return the observed order between two grids, None where roundoff limits an error."""
    if None in errors or min(errors) < ROUNDOFF:
        return None
    return log(errors[0] / errors[1]) / log(ratio)


def stalled(errors):
    """Return True if the last refinement did not reduce an error above roundoff."""
    errors = [e for e in errors if e is not None][-2:]
    return len(errors) == 2 and errors[1] >= ROUNDOFF and errors[1] > (1 - DECREASE) * errors[0]


def summarize(case, operator, axes, points):
    """Classify the measurements of one refinement and decide its status."""
    names = list(dict.fromkeys(k for p in points for k in p.get("values", ())))
    size = [p["grid"][axes[0]] for p in points]
    rows = []
    for name in names:
        kind = case.kind(name, operator)
        pairs = [p.get("values", {}).get(name) for p in points]
        row = {
            "observable": name,
            "kind": kind,
            "reference": [None if x is None else x[0] for x in pairs],
            "measured": [None if x is None else x[1] for x in pairs],
        }
        if kind != DIAGNOSTIC:
            errors = [None if x is None else abs(x[1] - x[0]) for x in pairs]
            row["error"] = errors
            if kind == ACCURACY:
                row["order"] = [
                    order(errors[i : i + 2], size[i + 1] / size[i]) for i in range(len(size) - 1)
                ]
                row["converging"] = not stalled(errors)
            else:
                row["broken"] = any(e is not None and e > ROUNDOFF for e in errors)
        rows.append(row)
    # accuracy never decides, so the status says nothing about convergence
    known = any(row["kind"] == IDENTITY for row in rows)
    status = "identities hold" if known else "no identity claimed"
    if any(row.get("broken") for row in rows):
        status = "broken identity"
    elif any("unresolved" in p for p in points):
        status = "unresolved"
    points = [{k: v for k, v in p.items() if k != "values"} for p in points]
    return {"refine": list(axes), "points": points, "observables": rows, "status": status}


def report(case, operator, *, axes=None, values=None, fixed=None, physics=None):
    """Run every refinement of a case, or only the one along ``axes``."""
    physics = {**case.physics, **(physics or {})}
    done, series = {}, []
    for group in case.refine if axes is None else (tuple(axes),):
        points = []
        for grid in grids(case, group, values, fixed):
            key = tuple(grid.items())
            if key not in done:
                done[key] = measure(case, operator, grid, physics)
            points.append(done[key])
        series.append(summarize(case, operator, group, points))
    return {
        "case": case.name,
        "question": case.question,
        "physics": physics,
        "operator": repr(operator),
        "series": series,
    }


def passed(result):
    """Return False for a broken identity or an unresolved grid."""
    return not any(s["status"] in ("broken identity", "unresolved") for s in result["series"])


def _line(cells):
    first, second, *rest = cells
    return f"  {first:<10} {second:<32}" + "".join(f"{x:>10}" for x in rest)


def _number(x, spec):
    return "-" if x is None else format(x, spec)


def render(result):
    """Format one report as text, with one column per grid and one per observed order."""
    physics = " ".join(f"{k}={v}" for k, v in result["physics"].items())
    lines = [
        f"{result['case']}  {result['question']}",
        f"  {result['operator']} {physics}".rstrip(),
    ]
    for s in result["series"]:
        points = s["points"]
        fixed = {k: v for k, v in points[0]["grid"].items() if k not in s["refine"]}
        note = " ".join(f"{k}={v}" for k, v in fixed.items() if v is not None)
        lines += ["", f"  refine {', '.join(s['refine'])}" + (f" at {note}" if note else "")]
        for axis in s["refine"]:
            lines.append(_line(["", axis, *(str(p["grid"][axis]) for p in points), "order"]))
        if any("dt" in p for p in points):
            lines.append(_line(["", "dt", *(_number(p.get("dt"), ".2e") for p in points)]))
        for kind in (IDENTITY, ACCURACY, DIAGNOSTIC):
            for row in (r for r in s["observables"] if r["kind"] == kind):
                cells = [_number(x, ".2e") for x in row.get("error", row["measured"])]
                cells += [_number(x, "z.1f") for x in row.get("order", ())]
                line = _line([kind, row["observable"], *cells])
                line += "  BROKEN" if row.get("broken") else ""
                line += "" if row.get("converging", True) else "  not converging"
                lines.append(line)
        for p in points:
            if "unresolved" in p:
                grid = " ".join(f"{k}={p['grid'][k]}" for k in s["refine"])
                lines.append(f"  unresolved {grid}: {p['unresolved']}")
        accuracy = [r for r in s["observables"] if r["kind"] == ACCURACY]
        count = sum(not r["converging"] for r in accuracy)
        note = f", {count} of {len(accuracy)} accuracy errors not converging" if count else ""
        lines.append(f"  {s['status']}{note}")
    return "\n".join(lines)


def errors(results):
    """Index the errors of a saved report by case, physics, grid and observable."""
    out = {}
    for result in results:
        physics = tuple(sorted(result["physics"].items()))
        for s in result["series"]:
            for row in s["observables"]:
                for point, error in zip(s["points"], row.get("error", ()), strict=False):
                    if error is not None:
                        grid = tuple(point["grid"].items())
                        out[result["case"], physics, grid, row["observable"]] = error
    return out


def compare(base, new):
    """Yield case, grid, observable, both errors and their ratio for the shared measurements."""
    old, current = errors(base), errors(new)
    for key in (k for k in current if k in old):
        case, _, grid, name = key
        a, b = old[key], current[key]
        yield case, grid, name, a, b, None if max(a, b) < ROUNDOFF or a == 0 else b / a
