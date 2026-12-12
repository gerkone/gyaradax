"""Shared paths, fits and job pool for the validation scripts.

The module level is numpy/scipy only, so the notebooks can import it without JAX.
All quantities are in GKW units: lengths in R_ref, velocities in
v_th,ref = sqrt(2 T_ref / m_ref), time in R_ref / v_th,ref, wavenumbers in
1 / rho_ref with rho_ref = m_ref v_th,ref / (e B_ref); ions are the reference species.
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.special import wofz

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("VALIDATION_DATA") or os.path.join(REPO, "notebooks", "validation", "data")
WORK = os.environ.get("VALIDATION_RUNS", "")
PYTHON = os.environ.get("GYX_PYTHON", sys.executable)
GKW_BIN = os.environ.get("GKW_BIN", "gkw.x")
GKW_ENV = os.environ.get("GKW_ENV", "")
GKW_VERSION = "GKW d3c02d8a (0.4-b1-1250), CPU build"
MPI_FLAGS = os.environ.get("VALIDATION_MPI_FLAGS", "")


def gkw_ranks(text):
    return math.prod(int(v) for v in re.findall(r"^\s*n_procs_\w+\s*=\s*(\d+)", text, re.M))


def plasma_dispersion(x):
    return 1j * np.sqrt(np.pi) * wofz(x)


def dispersion_zero(equation, guess):
    """Check the final residual even when MINPACK stops on a small step."""
    from scipy.optimize import fsolve

    root, info, _, message = fsolve(equation, guess, xtol=1e-13, full_output=True)
    residual = np.linalg.norm(info["fvec"])
    if not np.isfinite(residual) or residual > 1e-9:
        raise ValueError(f"Unresolved dispersion root (residual {residual:.3g}): {message}")
    return root


def work(*parts):
    # run directory under $validation_runs (required for runs, not for loading caches)
    if not WORK:
        raise RuntimeError("set VALIDATION_RUNS to the directory for run directories")
    return os.path.join(WORK, *parts)


def cache_path(group, name):
    return os.path.join(DATA, group, name)


def save_figure(group, fig, name):
    path = os.path.join(DATA, group, "figs", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)


def save_npz(path, meta=None, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    if meta is not None:
        arrays["meta"] = np.asarray(json.dumps(meta))
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), delete=False) as output:
        temporary = output.name
    try:
        with open(temporary, "wb") as output:
            np.savez_compressed(output, **arrays)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_npz(path):
    d = dict(np.load(path, allow_pickle=False))
    if "meta" in d:
        d["meta"] = json.loads(str(d["meta"]))
    return d


def stack_traces(ts, ys):
    """Pad traces to a common length, keeping per-point times when the grids differ."""
    if not ts or len(ts) != len(ys):
        raise ValueError("the cache needs at least one pair of time and diagnostic traces")
    n = max(map(len, ts))
    times = np.full((len(ts), n), np.nan)
    y = np.full((len(ys), n), np.nan + 1j * np.nan)
    for i, (t_i, y_i) in enumerate(zip(ts, ys, strict=True)):
        if len(t_i) != len(y_i) or len(t_i) == 0:
            raise ValueError(f"scan point {i}: expected a diagnostic value for every time sample")
        times[i, : len(t_i)] = t_i
        y[i, : len(t_i)] = y_i
    longest = times[int(np.argmax(list(map(len, ts))))]
    shared = all(np.array_equal(t_i, longest[: len(t_i)]) for t_i in ts)
    return (longest if shared else times), y


def trace(d, i):
    # time and trace of scan point i of a cache (t shared or per point), finite samples only
    t = d["t"][i] if np.ndim(d["t"]) == 2 else d["t"]
    y = d["y"][i]
    ok = np.isfinite(t) & np.isfinite(y)
    return t[ok], y[ok]


def matrix_pencil(y, dt, m):
    """Poles w and amplitudes a of y_n = sum_m a_m exp(-i w_m n dt)."""
    # Stack channel Hankel matrices to recover a shared pole set. Rows of
    # V^H already carry the phase of exp(-i*w*t). Conjugating flips its sign.
    n = len(y)
    width = n // 2 + 1 if y.ndim == 1 else min(n // 2 + 1, 256)
    windows = np.lib.stride_tricks.sliding_window_view(y, width, axis=0)
    # For long traces limit the number of Hankel rows. Keep consecutive
    # columns at the original cadence so high-frequency poles do not alias.
    stride = 1 if y.ndim == 1 else max(1, len(windows) // 256)
    mat = windows[::stride].reshape(-1, width)
    _, singular, vh = np.linalg.svd(mat, full_matrices=False)
    rank = np.count_nonzero(singular > singular[0] * np.finfo(float).eps * max(mat.shape))
    if rank == 0:
        raise ValueError("No wave signal")
    v = vh[: min(rank, m)].T
    z = np.linalg.eigvals(np.linalg.pinv(v[:-1]) @ v[1:])
    w = 1j * np.log(z) / dt
    a = np.linalg.lstsq(np.vander(z, n, increasing=True).T, y, rcond=None)[0]
    return w, a


def fit_oscillation(t, y, t0, t1, m=2):
    """Dominant oscillating pole (omega, gamma) of y(t) on [t0, t1], resampled uniformly."""
    sel = (t >= t0) & (t <= t1) & np.isfinite(y)
    tt, yy = t[sel], y[sel]
    stride = max(1, len(tt) // 1500)
    tt, yy = tt[::stride], yy[::stride]
    w, a = matrix_pencil(yy, np.mean(np.diff(tt)), m)
    a = a * np.exp(1j * w * tt[0])
    osc = np.abs(w.real) > 1e-3 * np.max(np.abs(w))
    i = np.argmax(np.where(osc, np.abs(a), -1.0))
    return abs(w[i].real), w[i].imag


def fit_residual(t, y, t0, t1, omega0=2.0):
    """Zonal residual: least-squares fit of c + A exp(g t) cos(w t + p) on [t0, t1]; returns c."""
    from scipy.optimize import curve_fit

    sel = (t >= t0) & (t <= t1) & np.isfinite(y)
    tt, yy = t[sel] - t0, y[sel]

    def model(x, c, a, g, w, p):
        return c + a * np.exp(g * x) * np.cos(w * x + p)

    best = None
    for w0 in (omega0, 0.8 * omega0, 1.2 * omega0):
        for p0 in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            try:
                par, _ = curve_fit(
                    model,
                    tt,
                    yy,
                    p0=(yy.mean(), yy.std() * 1.4 + 1e-6, -0.03, w0, p0),
                    maxfev=20000,
                )
            except RuntimeError:
                continue
            err = np.sum((model(tt, *par) - yy) ** 2)
            if yy.min() <= par[0] <= yy.max() and (best is None or err < best[0]):
                best = (err, par)
    # no fit inside the signal range: mean of the second half of the window
    return float(best[1][0]) if best is not None else float(yy[len(yy) // 2 :].mean())


def fit_damped_window(t, y, t0, t_max, w_est, m=3, n_decay=7.0, n_min=10):
    period = 2 * np.pi / w_est
    _, g = fit_oscillation(t, y, t0, min(t_max, t0 + 20 * period), m=m)
    t1 = min(t_max, t0 + n_decay / max(abs(g), 1e-12))
    return fit_oscillation(t, y, t0, max(t1, min(t_max, t0 + n_min * period)), m=m)


def box_smooth(t, y, period, passes=3):
    """y box-averaged ``passes`` times over one period."""
    n = max(1, int(round(period / np.mean(np.diff(t)))))
    ys = np.asarray(y, float).copy()
    for _ in range(passes):
        ys = np.convolve(ys, np.ones(n) / n, mode="same")
    return ys


class CpuPool:
    """Run GKW jobs within a shared rank budget."""

    def __init__(self, max_cores):
        self.max_cores = max_cores
        self.running = []
        self.failed = []

    def _reap(self):
        running = []
        for proc, cores, rundir in self.running:
            status = proc.poll()
            if status is None:
                running.append((proc, cores, rundir))
            elif status != 0 or not gkw_done(rundir):
                self.failed.append(os.path.join(rundir, "gkw.log"))
        self.running = running

    def submit(self, cwd, ncores):
        if not 1 <= ncores <= self.max_cores:
            raise ValueError(f"{ncores} ranks exceed the CPU pool budget of {self.max_cores}")
        while True:
            self._reap()
            if sum(n for _, n, _ in self.running) + ncores <= self.max_cores:
                break
            time.sleep(5)
        proc = subprocess.Popen(["bash", "-c", gkw_command(ncores)], cwd=cwd)
        self.running.append((proc, ncores, cwd))
        print(f"  started pid {proc.pid} in {cwd} ({ncores} cores)", flush=True)

    def wait(self):
        while self.running:
            self._reap()
            if self.running:
                time.sleep(5)
        if self.failed:
            raise RuntimeError("GKW runs failed; see " + ", ".join(self.failed))


def gyaradax_setup(case, **overrides):
    """Build the case for the analytical drivers' custom initial states and sampling."""
    from dataclasses import replace

    from omegaconf import OmegaConf

    from gyaradax.core.params import gkparams_from_config
    from gyaradax.geometry.geom import compute_geometry_from_config
    from gyaradax.interop import config_from_case
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.driver import _ensure_species_arrays

    config = config_from_case(case)
    config["geometry"].update(Rref=1.0, kxmax=case.kxmax, kymax=0.0)
    cfg = OmegaConf.create(config)
    options = dict(backend="jax", mixed_precision=False, fused_linear=False,
                   linear_arith="fp64", disable_per_ky_norm=True)
    options.update(overrides)
    params = gkparams_from_config(cfg, **options)
    params = replace(params, n_gpus_sp=1, n_gpus_vp=1, n_gpus_mu=1)
    geometry = _ensure_species_arrays(compute_geometry_from_config(cfg), params)
    return params, geometry, linear_precompute(geometry, params)


def gkw_command(nranks):
    src = f". {GKW_ENV} && " if GKW_ENV else ""
    return f"{src}mpirun -np {nranks} {MPI_FLAGS} {GKW_BIN} > gkw.log 2>&1"


def gkw_write(rundir, text):
    os.makedirs(rundir, exist_ok=True)
    with open(os.path.join(rundir, "input.dat"), "w") as f:
        f.write(text)


def gkw_done(rundir):
    log = os.path.join(rundir, "gkw.log")
    return os.path.exists(log) and "Run successfully completed" in open(log, errors="ignore").read()


def gkw_rhtest(rundir):
    """Time and the FSA ky = 0 potential of each kx from GKW's ``rhtest`` diagnostic (finit zonal / gam)."""
    t = np.loadtxt(os.path.join(rundir, "time.dat"), ndmin=2)[:, 0]
    re = np.loadtxt(os.path.join(rundir, "rhtest_real"), ndmin=2)
    im = np.loadtxt(os.path.join(rundir, "rhtest_imag"), ndmin=2)
    n = min(len(t), len(re))
    # one row of kx per binormal mode
    kx = np.loadtxt(os.path.join(rundir, "kxrh"), ndmin=2)[0]
    return t[:n], re[:n] + 1j * im[:n], kx


CODES = ("gyaradax", "GKW", "CGYRO", "GENE")
CODE_FILES = {"gyaradax": "gyaradax", "GKW": "gkw", "CGYRO": "cgyro", "GENE": "gene"}


def code_style(code):
    """Marker style of each code: gyaradax filled blue circles, the reference codes open markers."""
    from gyaradax.diagnostics.plot_utils import JAX_COLORS

    styles = {
        "gyaradax": dict(
            marker="o", color=JAX_COLORS["blue"], mfc=JAX_COLORS["blue"], ms=6, ls="none", zorder=6
        ),
        "GKW": dict(
            marker="s", color=JAX_COLORS["red"], mfc="none", ms=8, mew=1.3, ls="none", zorder=5
        ),
        "CGYRO": dict(
            marker="^", color=JAX_COLORS["green"], mfc="none", ms=8, mew=1.3, ls="none", zorder=5
        ),
        "GENE": dict(
            marker="D", color=JAX_COLORS["purple"], mfc="none", ms=7, mew=1.3, ls="none", zorder=5
        ),
    }
    return styles[code]


def run_script(script, args, gpu=None):
    """Run a validation script in a fresh process (JAX on ``gpu`` or on the CPU)."""
    env = dict(
        os.environ,
        PYTHONPATH=REPO,
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
    )
    if gpu is None:
        env["JAX_PLATFORMS"] = "cpu"
    else:
        env["JAX_PLATFORMS"] = "cuda"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    subprocess.run(
        [PYTHON, os.path.join(REPO, "scripts", "validation", script)] + list(args),
        env=env,
        check=True,
    )


def load_case(group, code, case, tag="", script=None, args=(), gpu=None, required_meta=None):
    """Load a compatible cache or generate it with the supplied driver."""
    path = cache_path(group, f"{CODE_FILES[code]}_{case}{tag}.npz")
    if os.path.exists(path):
        data = load_npz(path)
        if all(data.get("meta", {}).get(k) == v for k, v in (required_meta or {}).items()):
            return data
        raise ValueError(f"{path}: metadata does not match the requested run; use a fresh VALIDATION_DATA directory")
    if os.environ.get("VALIDATION_NO_RUN") or script is None:
        return None
    if code == "GKW":
        if not WORK or not (GKW_ENV or (shutil.which(GKW_BIN) and shutil.which("mpirun"))):
            return None
    run_script(script, args, gpu)
    data = load_npz(path)
    if any(data.get("meta", {}).get(k) != v for k, v in (required_meta or {}).items()):
        raise ValueError(f"{path}: cache metadata does not match the requested run")
    return data


def verdict(err, tol, in_range=True):
    if not in_range:
        return "not judged"
    if not np.isfinite(err):
        return "n/a"
    return "pass" if abs(err) <= tol else "FAIL"


def deviation_table(rows, title=None):
    """Print rows of (code, point, value, theory, tol, in_range) as a deviation table; returns the formatted rows."""
    head = ("code", "point", "value", "theory", "rel. err.", "tol.", "verdict")
    out = []
    for code, point, value, theory, tol, in_range in rows:
        if value is None or not np.isfinite(value):
            out.append((code, str(point), "", f"{theory:.5g}", "", f"{100 * tol:g}%", "not run"))
            continue
        err = (value - theory) / abs(theory)
        err_s = f"{100 * err:+.3f}%" if abs(err) < 1e-2 else f"{100 * err:+.1f}%"
        out.append(
            (
                code,
                str(point),
                f"{value:.5g}",
                f"{theory:.5g}",
                err_s,
                f"{100 * tol:g}%",
                verdict(err, tol, in_range),
            )
        )
    width = [max(len(str(r[i])) for r in [head] + out) for i in range(len(head))]
    if title:
        print(title)
    for r in [head] + out:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, width, strict=True)))
    return out


def gyx_minus_gkw(table):
    """Largest |err_gyaradax - err_GKW| (percentage points) over the points both codes ran, or None."""

    def errs(code):
        out = {}
        for r in table:
            if r[0] == code and r[4]:
                out[r[1]] = float(r[4].rstrip("%"))
        return out

    g, k = errs("gyaradax"), errs("GKW")
    common_points = [p for p in g if p in k]
    if not common_points:
        return None
    return max(abs(g[p] - k[p]) for p in common_points), len(common_points)


def markdown_summary(tables, tolerances):
    """Markdown table per case and code: judged points, largest |error|, tolerance and verdict counts.

    Args:
        tables: ``{case: rows}`` as returned by :func:`deviation_table`.
        tolerances: ``{case: tolerance text}``.

    Returns:
        Markdown text.
    """
    lines = [
        "| Case | Code | Points | Largest error | Tolerance | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for case, tab in tables.items():
        for code in CODES:
            rows = [r for r in tab if r[0] == code]
            if not rows:
                continue
            judged = [r for r in rows if r[-1] in ("pass", "FAIL")]
            if not judged:
                status = "not run" if all(r[-1] == "not run" for r in rows) else "not judged"
                lines.append(f"| {case} | {code} | 0 | | {tolerances[case]} | {status} |")
                continue
            worst = max(judged, key=lambda r: abs(float(r[4].rstrip("%"))))
            n_fail = sum(r[-1] == "FAIL" for r in judged)
            verdict = "pass" if n_fail == 0 else f"{n_fail} of {len(judged)} fail"
            lines.append(
                f"| {case} | {code} | {len(judged)} | {worst[4]} ({worst[1]}) | {tolerances[case]} | {verdict} |"
            )
    return "\n".join(lines)
