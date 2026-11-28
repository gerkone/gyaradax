"""Shared paths, fits, job pool and the GKW deck writer of the validation scripts.

The module level is numpy/scipy only, so the notebooks can import it without JAX.
All quantities are in GKW units: lengths in R_ref, velocities in
v_th,ref = sqrt(2 T_ref / m_ref), time in R_ref / v_th,ref, wavenumbers in
1 / rho_ref with rho_ref = m_ref v_th,ref / (e B_ref); ions are the reference species.
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "notebooks", "validation", "data")
FIGS = os.path.join(REPO, "notebooks", "validation", "figs")
WORK = os.environ.get("VALIDATION_RUNS", "")
PYTHON = os.environ.get("GYX_PYTHON", sys.executable)
GKW_BIN = os.environ.get("GKW_BIN", "gkw.x")
GKW_ENV = os.environ.get("GKW_ENV", "")
GKW_VERSION = "GKW d3c02d8a (0.4-b1-1250), CPU build"
MPI_FLAGS = os.environ.get("VALIDATION_MPI_FLAGS", "")
ME_D = 2.7244e-4  # m_e / m_d


def work(*parts):
    # run directory under $validation_runs (required for runs, not for loading caches)
    if not WORK:
        raise RuntimeError("set VALIDATION_RUNS to the directory for run directories")
    return os.path.join(WORK, *parts)


def cache_path(group, name):
    return os.path.join(DATA, group, name)


def save_npz(path, meta=None, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    if meta is not None:
        text = json.dumps(meta).replace(REPO, "<repo>")
        arrays["meta"] = np.asarray(text.replace(WORK, "$VALIDATION_RUNS") if WORK else text)
    np.savez_compressed(path, **arrays)


def load_npz(path):
    d = dict(np.load(path, allow_pickle=False))
    if "meta" in d:
        d["meta"] = json.loads(str(d["meta"]))
    return d


def stack_traces(ts, ys):
    """Pad traces of different lengths with NaN to one (n_scan, n_t) array; returns (t, y)."""
    n = max(len(t) for t in ts)
    i = int(np.argmax([len(t) for t in ts]))
    t = np.asarray(ts[i], float)
    y = np.full((len(ys), n), np.nan + 0j)
    for j, yy in enumerate(ys):
        y[j, : len(yy)] = yy
    return t, y


def trace(d, i):
    # time and trace of scan point i of a cache (t shared or per point), finite samples only
    t = d["t"][i] if np.ndim(d["t"]) == 2 else d["t"]
    y = d["y"][i]
    ok = np.isfinite(t) & np.isfinite(y)
    return t[ok], y[ok]


def matrix_pencil(y, dt, m):
    """Poles w and amplitudes a of y_n = sum_m a_m exp(-i w_m n dt)."""
    n = len(y)
    ell = n // 2
    mat = np.array([y[i : i + ell + 1] for i in range(n - ell)])
    _, _, vh = np.linalg.svd(mat, full_matrices=False)
    v = vh[:m].conj().T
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


def rel_err(value, theory):
    return (np.asarray(value) - np.asarray(theory)) / np.abs(np.asarray(theory))


class CpuPool:
    """Runs shell jobs with a bound on the total number of cores in use."""

    def __init__(self, max_cores):
        self.max_cores = max_cores
        self.running = []

    def _reap(self):
        self.running = [(p, n) for p, n in self.running if p.poll() is None]

    def submit(self, cmd, cwd, ncores, log="run.log"):
        while True:
            self._reap()
            if sum(n for _, n in self.running) + ncores <= self.max_cores:
                break
            time.sleep(5)
        with open(os.path.join(cwd, log), "w") as f:
            p = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
        self.running.append((p, ncores))
        print(f"  started pid {p.pid} in {cwd} ({ncores} cores)", flush=True)
        return p

    def wait(self):
        while True:
            self._reap()
            if not self.running:
                return
            time.sleep(10)


def _nml(name, entries):
    lines = [f"&{name}"]
    for k, v in entries.items():
        if isinstance(v, bool):
            v = ".true." if v else ".false."
        elif isinstance(v, str):
            v = f"'{v}'"
        elif isinstance(v, (float, np.floating)):
            v = repr(float(v))
        elif isinstance(v, np.integer):
            v = int(v)
        lines.append(f" {k} = {v}")
    lines.append("/")
    return "\n".join(lines)


def gkw_procs(ns, nvpar, nmu, nsp, cores):
    """GKW decomposition (n_procs_s, n_procs_vpar, n_procs_mu, n_procs_sp) with at most ``cores`` ranks."""
    best = (1, 1, 1, 1)
    for ps in (1, 2, 4, 8, 16, 32):
        for pv in (1, 2, 4, 8):
            for pm in (1, 2, 4):
                for psp in (1, nsp) if nsp > 1 else (1,):
                    n = ps * pv * pm * psp
                    ok = (
                        ns % ps == 0
                        and ns // ps >= 4
                        and nvpar % pv == 0
                        and nvpar // pv >= 4
                        and nmu % pm == 0
                        and n <= cores
                    )
                    # most ranks first, then the most s splitting
                    if ok and (n, ps) > (int(np.prod(best)), best[0]):
                        best = (ps, pv, pm, psp)
    return best


def gkw_input(
    geom, species, grid, control, mode, spcgeneral, collisions=None, cores=16, extra=None
):
    """GKW ``input.dat`` text from plain dicts (GKW names and units).

    Args:
        geom: ``&geom`` entries (``geom_type``, ``q``, ``shat``, ``eps``, Miller keys).
        species: list of ``&species`` dicts (``mass``, ``z``, ``temp``, ``dens``, ``rlt``, ``rln``);
            with adiabatic electrons the electron block comes last and is not counted.
        grid: ``ns``, ``nvpar``, ``nmu``, ``nx``, ``nmod``, ``nperiod``, ``vpmax``, ``nsp``.
        control: ``&control`` entries (``dtim``, ``ntime``, ``naverage``, ``disp_par``, ...).
        mode: ``&mode`` entries.
        spcgeneral: ``&spcgeneral`` entries.
        collisions: ``&collisions`` entries or None.
        cores: Upper bound on MPI ranks.
        extra: Further namelists as ``{name: entries}``.

    Returns:
        ``(text, n_ranks)``.
    """
    nsp = grid["nsp"]
    ps, pv, pm, psp = gkw_procs(grid["ns"], grid["nvpar"], grid["nmu"], nsp, cores)
    ctrl = dict(
        silent=True,
        order_of_the_scheme="fourth_order",
        parallel_boundary_conditions="open",
        read_file=False,
        non_linear=False,
        zonal_adiabatic=True,
        method="EXP",
        meth=2,
        nlapar=False,
        collisions=collisions is not None,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        normalized=False,
        io_legacy=True,
        io_format="ascii",
    )
    ctrl.update(control)
    gs = dict(
        nx=grid["nx"],
        n_s_grid=grid["ns"],
        n_mu_grid=grid["nmu"],
        n_vpar_grid=grid["nvpar"],
        nmod=grid["nmod"],
        nperiod=grid.get("nperiod", 1),
        number_of_species=nsp,
        vpmax=grid.get("vpmax", 3.0),
        n_procs_s=ps,
        n_procs_vpar=pv,
        n_procs_mu=pm,
    )
    if psp > 1:
        gs["n_procs_sp"] = psp
    parts = [
        _nml("control", ctrl),
        _nml("gridsize", gs),
        _nml("mode", mode),
        _nml("geom", geom),
        _nml("spcgeneral", spcgeneral),
    ]
    for sp in species:
        parts.append(_nml("species", dict(uprim=0.0, **sp)))
    if collisions is not None:
        parts.append(_nml("collisions", collisions))
    for name, entries in (extra or {}).items():
        parts.append(_nml(name, entries))
    return "\n".join(parts) + "\n", ps * pv * pm * psp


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


def gkw_read_columns(rundir, name):
    return np.loadtxt(os.path.join(rundir, name), ndmin=2)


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
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    subprocess.run(
        [PYTHON, os.path.join(REPO, "scripts", "validation", script)] + list(args),
        env=env,
        check=True,
    )


def load_case(group, code, case, tag="", script=None, args=(), gpu=None, run_missing=True):
    """Cache of one code and case; runs ``script`` when it is missing, returns None when it still is."""
    path = cache_path(group, f"{CODE_FILES[code]}_{case}{tag}.npz")
    run_missing = run_missing and not os.environ.get("VALIDATION_NO_RUN")
    if not os.path.exists(path) and run_missing and script is not None:
        run_script(script, args, gpu)
    return load_npz(path) if os.path.exists(path) else None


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
        print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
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
