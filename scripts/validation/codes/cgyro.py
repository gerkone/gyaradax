"""CGYRO decks, runs and converted traces for the analytical validation suite.

Inputs are plain dicts in GKW units: lengths in R_ref, time in R_ref / v_th,ref with
v_th,ref = sqrt(2 T_ref / m_ref), wavenumbers in 1 / rho_ref, rho_ref = m_ref v_th,ref / (e B_ref),
B_ref the vacuum toroidal field at R_ref, T_ref = T_i, m_ref = m_i. Decks use RMAJ = 1 and
RMIN = eps, so CGYRO's a equals R_ref and the factors are t_GKW = sqrt(2) t_CGYRO,
rate_GKW = rate_CGYRO / sqrt(2), k rho_ref = sqrt(2) b_u k rho_s (b_u = B_unit / B_ref).
CGYRO normalises temperatures to T_norm = T_ref here (ion TEMP = 1).

Usage:
    python cgyro.py --case z1 [--grid fine] [--cores 16]   # decks, runs, npz cache
    python cgyro.py --case z1 --collect                    # cache from existing run dirs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

import numpy as np

# environment scripts of the cpu and gpu builds (set gacode_root and path), and the run-directory root
ENV_CPU = os.environ.get("CGYRO_ENV_CPU", "")
ENV_GPU = os.environ.get("CGYRO_ENV_GPU", "")
RUNS = os.path.join(os.environ.get("VALIDATION_RUNS", "."), "runs", "cgyro")
DATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notebooks", "validation", "data"
)
VERSION = "gacode 1df9cdc (hub CPU build LAB_CPU, NVHPC 26.3)"
BUILDS = {"cpu": "CPU (LAB_CPU, OpenMP)", "gpu": "GPU (LAB_GPU, OpenACC)"}
SQRT2 = math.sqrt(2.0)
MASS_E = 2.7244e-4

ZGRID = {
    "base": dict(n_theta=96, n_xi=64, n_energy=48, e_max=8.0),
    "fine": dict(n_theta=128, n_xi=96, n_energy=32, e_max=8.0),
    "wide": dict(n_theta=96, n_xi=64, n_energy=64, e_max=16.0),
}
CGRID = {
    "base": dict(n_theta=96, n_xi=48, n_energy=16, e_max=8.0),
    "fine": dict(n_theta=96, n_xi=64, n_energy=32, e_max=8.0),
}
KGRID = {
    "base": dict(n_theta=24, n_xi=48, n_energy=12, e_max=8.0),
    "fine": dict(n_theta=48, n_xi=96, n_energy=16, e_max=8.0),
}
EGRID = {
    "base": dict(n_theta=24, n_xi=64, n_energy=12, e_max=8.0),
    "fine": dict(n_theta=32, n_xi=128, n_energy=16, e_max=8.0),
}

# scan points of each case; "fine" lists the points rerun on the fine grid
CASES = {
    "z1": dict(
        backend="gpu",
        group="zonal_gam",
        kind="zonal",
        grids=ZGRID,
        scan="eps",
        values=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
        fine=[0.10],
        q=1.3,
        eps=None,
        kx=0.025,
        kappa=1.0,
        dt=0.02,
        t_end=150.0,
        print_dt=0.25,
    ),
    "z2": dict(
        backend="gpu",
        group="zonal_gam",
        kind="zonal",
        grids=ZGRID,
        scan="kx",
        values=[0.0125, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0],
        fine=[0.05, 1.2],
        q=1.4,
        eps=0.1,
        kx=None,
        kappa=1.0,
        dt=0.02,
        t_end=100.0,
        print_dt=0.25,
    ),
    "z3": dict(
        backend="gpu",
        group="zonal_gam",
        kind="zonal",
        grids=ZGRID,
        scan="kappa",
        values=[1.0, 1.5, 2.0, 2.5, 3.0],
        fine=[2.0],
        q=1.4,
        eps=0.1,
        kx=0.01,
        kappa=None,
        shat=0.8,
        dt=0.02,
        t_end=150.0,
        print_dt=0.25,
    ),
    "z4": dict(
        backend="gpu",
        group="zonal_gam",
        kind="zonal",
        grids=ZGRID,
        scan="q",
        values=[1.5, 2.0, 2.5, 3.0, 3.5],
        fine=[2.0],
        q=None,
        eps=0.1,
        kx=0.055,
        kappa=1.0,
        dt=0.02,
        t_end=60.0,
        print_dt=0.1,
    ),
    "c1": dict(
        backend="gpu",
        group="collisions",
        kind="zonal",
        grids=CGRID,
        scan="eps_nu",
        values=[(0.1, 1e-3), (0.1, 2e-3), (0.2, 1e-3), (0.2, 2e-3)],
        fine=[(0.1, 2e-3)],
        q=1.4,
        kx=0.01,
        kappa=1.0,
        dt=0.02,
        t_end=None,
        print_dt=1.0,
        # pitch-angle scattering (nu_d, cgyro_init_collision.f90:120-138) + momentum restoring
        collision={
            "COLLISION_MODEL": 4,
            "COLLISION_MOM_RESTORE": 1,
            "COLLISION_ENE_RESTORE": 0,
            "COLLISION_ENE_DIFFUSION": 0,
            "COLLISION_KPERP": 0,
        },
    ),
    "c1full": dict(
        backend="gpu",
        group="collisions",
        kind="zonal",
        grids=CGRID,
        scan="eps_nu",
        values=[(0.1, 1e-3), (0.1, 2e-3), (0.2, 1e-3), (0.2, 2e-3)],
        fine=[(0.1, 2e-3)],
        q=1.4,
        kx=0.01,
        kappa=1.0,
        dt=0.02,
        t_end=None,
        print_dt=1.0,
        # sugama operator with pitch-angle and energy scattering, momentum and energy restoring
        collision={
            "COLLISION_MODEL": 4,
            "COLLISION_MOM_RESTORE": 1,
            "COLLISION_ENE_RESTORE": 1,
            "COLLISION_ENE_DIFFUSION": 1,
            "COLLISION_KPERP": 0,
        },
    ),
    "k1": dict(
        group="kinetic",
        kind="iaw",
        grids=KGRID,
        scan="te_ti",
        values=[1.0, 2.0, 3.0, 5.0, 10.0],
        fine=[1.0, 5.0],
        kx=0.05,
        q=0.05,
        drift=True,
        dt=0.0005,
        t_end=2.0,
        print_dt=0.004,
    ),
    "k1kx": dict(
        group="kinetic",
        kind="iaw",
        grids=KGRID,
        scan="kx",
        values=[0.05, 0.3, 0.6, 1.0, 1.5],
        fine=[1.0],
        te_ti=1.0,
        q=0.05,
        drift=True,
        dt=0.0005,
        t_end=2.0,
        print_dt=0.004,
    ),
    "k1q1nodrift": dict(
        group="kinetic",
        kind="iaw",
        grids=KGRID,
        scan="te_ti",
        values=[1.0, 2.0, 3.0, 5.0, 10.0],
        fine=[],
        kx=0.05,
        q=1.0,
        drift=False,
        dt=0.01,
        t_end=40.0,
        print_dt=0.05,
    ),
    "e1": dict(
        backend="gpu",
        group="electromagnetic",
        kind="kaw",
        grids=EGRID,
        scan="beta_kde",
        values=[(b, k) for b in (2.7244e-4, 2.7244e-5) for k in (0.03, 0.1, 0.3, 1.0, 3.0)],
        fine=[(2.7244e-4, 1.0), (2.7244e-5, 3.0)],
        periods=20.0,
    ),
}


def b_unit_ratio(
    eps: float,
    kappa: float = 1.0,
    delta: float = 0.0,
    shift: float = 0.0,
    s_kappa: float = 0.0,
    s_delta: float = 0.0,
    n: int = 4096,
) -> float:
    """B_unit / B_ref of a Miller surface with vacuum B_t = B_ref R_0 / R.

    b_u = (R_0 / (2 pi r)) oint J dtheta / R with J = R_r Z_theta - R_theta Z_r, from
    q = (1 / 2 pi) oint B_t / (R B_p) dl and B_unit = (q / r) dpsi/dr.

    Args:
        eps: r / R_0.
        kappa: Elongation.
        delta: Triangularity.
        shift: dR_0 / dr.
        s_kappa: r dkappa/dr / kappa.
        s_delta: r ddelta/dr.
        n: Number of theta points.

    Returns:
        B_unit / B_ref.
    """
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    x = np.arcsin(delta)
    arg = th + x * np.sin(th)
    r, r0 = eps, 1.0
    big_r = r0 + r * np.cos(arg)
    r_r = shift + np.cos(arg) - np.sin(arg) * np.sin(th) * s_delta / np.sqrt(1.0 - delta**2)
    r_t = -r * np.sin(arg) * (1.0 + x * np.cos(th))
    z_r = kappa * np.sin(th) * (1.0 + s_kappa)
    z_t = kappa * r * np.cos(th)
    jac = r_r * z_t - r_t * z_r
    return float(r0 / r * np.mean(jac / big_r))


def flux_tube_deck(
    geo: dict, species: list, grid: dict, run: dict, extra: dict | None = None
) -> dict:
    """Generic linear flux-tube deck (CGYRO keys) from GKW-unit inputs.

    Args:
        geo: q, shat, eps, and optional kappa, delta, s_kappa, s_delta, shift (dR_0/dr), zeta.
        species: dicts with z, mass, dens, temp (T / T_ref), rlt, rln (R / L gradients).
            An adiabatic-electron run passes only ions and sets run['adiabatic'] = True.
        grid: n_theta, n_xi, n_energy, e_max, n_radial, box_size, and ky (k_theta rho_ref
            of n = 1, GKW kthrho at b_u) or kr (k_r rho_ref of the first radial mode).
        run: dt, t_end, print_dt (GKW units), and optional zf_test, n_field, te_ti (adiabatic
            electrons), beta (GKW beta_ref), coll_freq (GKW coll_freq of the reference ions),
            collision dict.
        extra: Raw CGYRO keys added last.

    Returns:
        Ordered dict of CGYRO input keys.
    """
    eps = geo["eps"]
    kappa = geo.get("kappa", 1.0)
    b_u = b_unit_ratio(
        eps,
        kappa,
        geo.get("delta", 0.0),
        geo.get("shift", 0.0),
        geo.get("s_kappa", 0.0),
        geo.get("s_delta", 0.0),
    )
    d = {
        "EQUILIBRIUM_MODEL": 2,
        "RMAJ": 1.0,
        "RMIN": eps,
        "Q": geo["q"],
        "S": geo["shat"],
        "SHIFT": geo.get("shift", 0.0),
        "KAPPA": kappa,
        "S_KAPPA": geo.get("s_kappa", 0.0),
        "DELTA": geo.get("delta", 0.0),
        "S_DELTA": geo.get("s_delta", 0.0),
        "ZETA": geo.get("zeta", 0.0),
        "S_ZETA": 0.0,
    }
    box = grid.get("box_size", 1)
    if "kr" in grid:
        # k_r rho_s of px = 1 is 2 pi s ky / box_size (cgyro_make_profiles.f90, cgyro_equilibrium.f90)
        d["KY"] = grid["kr"] / (SQRT2 * b_u) * box / (2.0 * math.pi * geo["shat"])
    else:
        d["KY"] = grid["ky"] / (SQRT2 * b_u)
    d.update(
        {
            "N_TOROIDAL": 1,
            "TOROIDALS_PER_PROC": 1,
            "BOX_SIZE": box,
            "N_RADIAL": grid.get("n_radial", 1),
            "N_THETA": grid["n_theta"],
            "N_XI": grid["n_xi"],
            "N_ENERGY": grid["n_energy"],
            "E_MAX": grid.get("e_max", 8.0),
            "NONLINEAR_FLAG": 0,
        }
    )
    print_step = max(1, int(round(run["print_dt"] / run["dt"])))
    # freq_tol 0 disables the linear-convergence exit (cgyro_freq.f90:80)
    d.update(
        {
            "DELTA_T_METHOD": 0,
            "DELTA_T": run["dt"] / SQRT2,
            "MAX_TIME": run["t_end"] / SQRT2,
            "PRINT_STEP": print_step,
            "RESTART_STEP": run.get("restart_step", 1000000),
            "FREQ_TOL": 0.0,
            "N_FIELD": run.get("n_field", 1),
        }
    )
    if run.get("zf_test"):
        d["ZF_TEST_MODE"] = run["zf_test"]
    ions = [s for s in species if s["z"] > 0]
    ele = [s for s in species if s["z"] < 0]
    d["N_SPECIES"] = len(species)
    for i, s in enumerate(species, start=1):
        d.update(
            {
                f"Z_{i}": s["z"],
                f"MASS_{i}": s["mass"],
                f"DENS_{i}": s["dens"],
                f"TEMP_{i}": s["temp"],
                f"DLNTDR_{i}": s.get("rlt", 0.0),
                f"DLNNDR_{i}": s.get("rln", 0.0),
            }
        )
    if run.get("adiabatic", not ele):
        d.update(
            {"AE_FLAG": 1, "MASS_AE": MASS_E, "TEMP_AE": run.get("te_ti", 1.0), "DENS_AE": 1.0}
        )
        t_e, n_e, m_e = d["TEMP_AE"], 1.0, MASS_E
    else:
        d["AE_FLAG"] = 0
        t_e, n_e, m_e = ele[0]["temp"], ele[0]["dens"], ele[0]["mass"]
    if "beta" in run:
        # gkw beta_ref = betae_unit b_u^2 / (n_e t_e)
        d["BETAE_UNIT"] = run["beta"] * n_e * t_e / b_u**2
    nu = run.get("coll_freq", 0.0)
    if nu > 0.0:
        ion = ions[0]
        # cgyro nu_s = sqrt(2) pi n e^4 lnl / (m^1/2 t^3/2) = 1/tau_ii in c_s/a; nu_i = nu_ee z^4 (n_i/n_e) sqrt(m_e/m_i) (t_e/t_i)^1.5
        nu_i = nu * SQRT2
        d["NU_EE"] = nu_i / (
            ion["z"] ** 4
            * ion["dens"]
            / n_e
            * math.sqrt(m_e / ion["mass"])
            * (t_e / ion["temp"]) ** 1.5
        )
        d.update(run.get("collision", {}))
    else:
        d["NU_EE"] = 0.0
    if extra:
        d.update(extra)
    return d


def zonal_deck(
    q: float,
    eps: float,
    kx: float,
    grid: dict,
    run: dict,
    kappa: float = 1.0,
    shat: float = 1.0,
    coll_freq: float = 0.0,
    collision: dict | None = None,
) -> dict:
    """Zonal-flow test deck (ZF_TEST_MODE = 1), one radial mode, adiabatic electrons with FSA."""
    ion = {"z": 1.0, "mass": 1.0, "dens": 1.0, "temp": 1.0}
    run = {"zf_test": 1, "adiabatic": True, **run}
    if coll_freq > 0.0:
        run.update(coll_freq=coll_freq, collision=collision or {})
    return flux_tube_deck(
        {"q": q, "shat": shat, "eps": eps, "kappa": kappa},
        [ion],
        {**grid, "kr": kx, "n_radial": 1, "box_size": 1},
        run,
    )


def iaw_deck(
    te_ti: float, kx: float, grid: dict, run: dict, q: float = 1.0, drift: bool = True
) -> dict:
    """Ion acoustic wave deck: n = 0, k_x, k_par = 1/(q R) for m = 1, eps = 1e-3, adiabatic electrons."""
    ion = {"z": 1.0, "mass": 1.0, "dens": 1.0, "temp": 1.0}
    extra = None if drift else {"SCALE_INDEX": 1, "SCALE_DRIFT": 0.0}
    return flux_tube_deck(
        {"q": q, "shat": 1.0, "eps": 1e-3},
        [ion],
        {**grid, "kr": kx, "n_radial": 1, "box_size": 1},
        {"zf_test": 1, "adiabatic": True, "te_ti": te_ti, **run},
        extra,
    )


def kaw_deck(beta: float, kx: float, grid: dict, run: dict) -> dict:
    """Shear Alfven wave deck: n = 0, k_x, q = 1, eps = 1e-3, kinetic ions and electrons, A_par."""
    ion = {"z": 1.0, "mass": 1.0, "dens": 1.0, "temp": 1.0}
    ele = {"z": -1.0, "mass": MASS_E, "dens": 1.0, "temp": 1.0}
    return flux_tube_deck(
        {"q": 1.0, "shat": 1.0, "eps": 1e-3},
        [ion, ele],
        {**grid, "kr": kx, "n_radial": 1, "box_size": 1},
        {"zf_test": 1, "adiabatic": False, "n_field": 2, "beta": beta, **run},
    )


def write_input(run_dir: str, deck: dict) -> str:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "input.cgyro")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(f"{k}={v}\n" for k, v in deck.items())
    return path


def write_t0_deck(run_dir: str, deck: dict) -> str:
    # write the companion t0 run (one step of 1e-7) whose first field print is the t = 0 field
    d = {**deck, "DELTA_T": 1e-7, "MAX_TIME": 1e-7, "PRINT_STEP": 1}
    sub = os.path.join(run_dir, "t0")
    write_input(sub, d)
    return sub


def prep_restart_deck(deck: dict) -> dict:
    # one step, restart file written after it (cgyro_write_restart)
    return {**deck, "MAX_TIME": deck["DELTA_T"], "PRINT_STEP": 1, "RESTART_STEP": 1}


def run_cgyro(
    run_dir: str, nomp: int = 4, gpu: int | None = None, wait: bool = True, host: str | None = None
):
    """Run CGYRO in run_dir with one MPI rank (CPU build, or the GPU build on device gpu of host)."""
    env_file = ENV_GPU if gpu is not None else ENV_CPU
    src = f". {env_file}; " if env_file else ""
    dev = (
        f"export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu};"
        if gpu is not None
        else ""
    )
    cmd = f"{src}{dev} cd {run_dir} && exec cgyro -e . -n 1 -nomp {nomp} > run.log 2>&1 < /dev/null"
    argv = ["ssh", host, f"bash -c '{cmd}'"] if host else ["bash", "-c", cmd]
    p = subprocess.Popen(argv)
    if wait:
        p.wait()
    return p


def gpu_free(host: str, gpu: int) -> bool:
    """True when no compute process runs on GPU index gpu (PCI bus order) of host."""
    q = (
        "nvidia-smi --query-gpu=index,uuid --format=csv,noheader; echo ---; "
        "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader"
    )
    argv = ["ssh", host, q] if host else ["bash", "-c", q]
    out = subprocess.run(argv, capture_output=True, text=True, timeout=60).stdout
    gpus, apps = out.split("---")
    uuid = dict(line.split(", ") for line in gpus.strip().splitlines())[str(gpu)]
    return uuid not in apps


def run_gpu_queue(dirs: list, host: str | None = None, gpus: tuple = (0,)) -> None:
    """Run CGYRO (GPU build) in each directory, one job per GPU at a time; skips finished runs.

    Checks nvidia-smi on the host before every launch and stops queueing on a GPU that
    another process is using.

    Args:
        dirs: Run directories.
        host: GPU host reached by ssh, or None for this machine.
        gpus: GPU indices (PCI bus order).
    """
    queue = [d for d in dirs if not finished(d)]
    slots = {g: None for g in gpus}
    t0 = time.time()
    while queue or any(p is not None for p in slots.values()):
        for g, p in slots.items():
            if p is not None and p.poll() is not None:
                slots[g] = None
            if slots[g] is None and queue:
                if not gpu_free(host, g):
                    print(f"[{time.time() - t0:7.1f}s] {host} GPU {g} busy, dropped", flush=True)
                    slots.pop(g)
                    break
                rd = queue.pop(0)
                slots[g] = run_cgyro(rd, nomp=4, gpu=g, wait=False, host=host)
                print(f"[{time.time() - t0:7.1f}s] start {rd} on {host} GPU {g}", flush=True)
        if not slots:
            raise RuntimeError("no free GPU left")
        time.sleep(2)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


def finished(run_dir: str) -> bool:
    path = os.path.join(run_dir, "out.cgyro.info")
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        return "terminated at max time" in f.read()


def run_many(dirs: list, cores: int = 16, nomp: int = 4) -> None:
    """Run CGYRO in each directory, at most cores // nomp at once; skips finished runs."""
    queue = [d for d in dirs if not finished(d)]
    running = []
    t0 = time.time()
    while queue or running:
        running = [p for p in running if p.poll() is None]
        while queue and len(running) < max(1, cores // nomp):
            rd = queue.pop(0)
            running.append(run_cgyro(rd, nomp=nomp, wait=False))
            print(f"[{time.time() - t0:7.1f}s] start {rd} pid {running[-1].pid}", flush=True)
        time.sleep(1)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


def read_grids(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "out.cgyro.grids"), encoding="utf-8") as f:
        vals = f.read().split()
    keys = ["n_toroidal", "n_species", "n_field", "n_radial", "n_theta", "n_energy", "n_xi"]
    return {k: int(v) for k, v in zip(keys, vals)}


def read_time(run_dir: str) -> np.ndarray:
    return np.loadtxt(os.path.join(run_dir, "out.cgyro.time"), ndmin=2)[:, 0]


def read_bmag(run_dir: str, n_theta: int) -> np.ndarray:
    raw = np.fromfile(os.path.join(run_dir, "bin.cgyro.geo"), dtype=np.uint8)
    dtype = np.float64 if raw.size == 13 * n_theta * 8 else np.float32
    return raw.view(dtype).astype(float).reshape(13, n_theta)[2]


def read_theta(run_dir: str) -> np.ndarray:
    g = read_grids(run_dir)
    with open(os.path.join(run_dir, "out.cgyro.grids"), encoding="utf-8") as f:
        vals = f.read().split()
    i0 = 11 + g["n_radial"]
    return np.array(vals[i0 : i0 + g["n_theta"]], dtype=float)


def read_vgrid(run_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Energy (m v^2 / 2T) and xi (v_par / v) nodes from out.cgyro.grids."""
    g = read_grids(run_dir)
    with open(os.path.join(run_dir, "out.cgyro.grids"), encoding="utf-8") as f:
        vals = f.read().split()
    i0 = 11 + g["n_radial"] + g["n_theta"]
    energy = np.array(vals[i0 : i0 + g["n_energy"]], dtype=float)
    xi = np.array(vals[i0 + g["n_energy"] : i0 + g["n_energy"] + g["n_xi"]], dtype=float)
    return energy, xi


def read_fieldb(run_dir: str, field: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Field history of a ZF or single-mode run: t (CGYRO units) and f[t, ir, theta]."""
    g = read_grids(run_dir)
    name = ["bin.cgyro.phib", "bin.cgyro.aparb", "bin.cgyro.bparb"][field]
    raw = np.fromfile(os.path.join(run_dir, name), dtype=np.uint8)
    t = read_time(run_dir)
    per = g["n_theta"] * g["n_radial"]
    # pick the precision whose record count matches the time file (a running job may differ by one)
    counts = {dt: raw.size // (per * np.dtype(dt).itemsize) for dt in (np.complex128, np.complex64)}
    dt = min(counts, key=lambda k: abs(counts[k] - t.size))
    n = min(counts[dt], t.size)
    f = raw[: n * per * np.dtype(dt).itemsize].view(dt).astype(np.complex128)
    return t[:n], f.reshape(n, g["n_radial"], g["n_theta"])


def fsa(f: np.ndarray, bmag: np.ndarray) -> np.ndarray:
    # cgyro w_theta = g_theta / b with constant g_theta (constant_stream_flag = 1)
    w = 1.0 / bmag
    return (f * w).sum(axis=-1) / w.sum()


def zonal_trace(run_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """FSA phi(t) / phi(0) of the first radial mode and t in GKW units, t = 0 from the t0 run."""
    t, f = read_fieldb(run_dir)
    bmag = read_bmag(run_dir, f.shape[-1])
    y = fsa(f[:, 0, :], bmag)
    _, f0 = read_fieldb(os.path.join(run_dir, "t0"))
    y0 = fsa(f0[0, 0, :], bmag)
    return np.concatenate([[0.0], t * SQRT2]), np.concatenate([[1.0], y / y0])


def m1_trace(run_dir: str, field: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Field projected on exp(i theta), divided by its t = 0 value (t0 run), and t in GKW units."""
    t, f = read_fieldb(run_dir, field)
    th = read_theta(run_dir)
    y = (f[:, 0, :] * np.exp(-1j * th)).mean(axis=-1)
    _, f0 = read_fieldb(os.path.join(run_dir, "t0"), field)
    y0 = (f0[0, 0, :] * np.exp(-1j * th)).mean()
    return np.concatenate([[0.0], t * SQRT2]), np.concatenate([[1.0], y / y0])


def recurrence_time(t: np.ndarray, y: np.ndarray, window: int = 40) -> float:
    """First time after the envelope minimum where the envelope regrows by 3x (NaN if never)."""
    a = np.abs(y)
    env = np.array([a[max(0, i - window // 2) : i + window // 2 + 1].max() for i in range(len(a))])
    i0 = int(np.argmin(env[window:])) + window if len(env) > 2 * window else len(env) - 1
    grow = np.nonzero((env[i0:] > 3.0 * env[i0]) & (env[i0:] > 0.05))[0]
    return float(t[i0 + grow[0]]) if grow.size else float("nan")


def write_restart_h(prep_dir: str, dst_dir: str, h: np.ndarray) -> None:
    """Write bin.cgyro.restart in dst_dir with h_x = h[species, energy, xi, radial, theta].

    Uses the header of the one-rank restart file written in prep_dir (velocity order 1,
    one toroidal slot) and no tag file, so CGYRO starts from it at t = 0 (restart_flag 2,
    cgyro_init_h.F90).

    Args:
        prep_dir: Run directory of the prep run (prep_restart_deck) with the same grid.
        dst_dir: Run directory to start from h.
        h: Complex h_x / F0 on the CGYRO grid.
    """
    src = os.path.join(prep_dir, "bin.cgyro.restart")
    hdr = np.fromfile(src, dtype="<i4", count=12)
    n_theta, n_radial, n_species, n_xi, n_energy, n_tor, vorder, nt_loc, nv_loc = hdr[2:11]
    nv = n_energy * n_xi * n_species
    if vorder != 1 or nt_loc != 1 or n_tor != 1 or nv_loc != nv:
        raise ValueError(f"{src}: expected one rank, one toroidal slot, velocity order 1")
    head = np.fromfile(src, dtype=np.uint8, count=16384)
    # iv = (ie n_xi + ix) n_species + is, ic = ir n_theta + it, fortran h_x(ic, iv)
    data = (
        np.asarray(h, dtype=np.complex128).transpose(1, 2, 0, 3, 4).reshape(nv, n_radial * n_theta)
    )
    os.makedirs(dst_dir, exist_ok=True)
    with open(os.path.join(dst_dir, "bin.cgyro.restart"), "wb") as f:
        f.write(head.tobytes())
        f.write(data.astype("<c16").tobytes())
    tag = os.path.join(dst_dir, "out.cgyro.tag")
    if os.path.exists(tag):
        os.remove(tag)


def m1_start(run_dir: str, deck: dict, kind: str, amp: float = 1e-6) -> None:
    """Prep run plus restart files that start run_dir and its t0 run from an m = 1 perturbation.

    iaw: ion h_x = amp exp(i theta) (density). kaw: electron h_x = amp v_par / v_th,e exp(i theta)
    (parallel current), v_par / v_th,e = xi sqrt(2 energy).

    Args:
        run_dir: Run directory (its input.cgyro and t0/ written separately).
        deck: The run's deck.
        kind: "iaw" or "kaw".
        amp: Amplitude of h_x / F0.
    """
    prep = os.path.join(run_dir, "prep")
    if not os.path.exists(os.path.join(prep, "bin.cgyro.restart")):
        write_input(prep, prep_restart_deck(deck))
        run_cgyro(prep, nomp=2)
    g = read_grids(prep)
    th = read_theta(prep)
    e, xi = read_vgrid(prep)
    h = np.zeros((g["n_species"], g["n_energy"], g["n_xi"], g["n_radial"], g["n_theta"]), complex)
    ph = np.exp(1j * th)
    if kind == "iaw":
        h[0] = amp * ph
    else:
        vpar = xi[None, :] * np.sqrt(2.0 * e[:, None])
        h[1] = amp * vpar[:, :, None, None] * ph
    for sub in (run_dir, os.path.join(run_dir, "t0")):
        write_restart_h(prep, sub, h)


def save_npz(path: str, traces: list, scans: dict, meta: dict) -> None:
    """Store (t, y) traces padded with NaN to a common length, the scan arrays and meta json."""
    n = max(len(y) for _, y in traces)
    y = np.full((len(traces), n), np.nan + 1j * np.nan, dtype=np.complex128)
    tt = np.full((len(traces), n), np.nan)
    for i, (ti, yi) in enumerate(traces):
        y[i, : len(yi)] = yi
        tt[i, : len(ti)] = ti
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, t=tt, y=y, **{k: np.asarray(v) for k, v in scans.items()}, meta=json.dumps(meta)
    )


def _label(v) -> str:
    return "_".join(f"{x:g}" for x in v) if isinstance(v, tuple) else f"{v:g}"


def case_jobs(name: str, grid: str) -> list:
    """(run_dir, deck, kind) of every scan point of a case on the base or fine grid."""
    c = CASES[name]
    g = c["grids"][grid]
    vals = c["values"] if grid in ("base", "wide") else c["fine"]
    out = []
    for v in vals:
        rd = os.path.join(RUNS, name, grid, f"{c['scan']}{_label(v)}")
        if c["kind"] == "zonal":
            p = {k: c.get(k) for k in ("q", "eps", "kx", "kappa")}
            run = dict(dt=c["dt"], t_end=c["t_end"], print_dt=c["print_dt"])
            nu = 0.0
            if c["scan"] == "eps_nu":
                p["eps"], nu = v
                run["t_end"] = 1.2 / nu
            else:
                p[c["scan"]] = v
            d = zonal_deck(
                p["q"],
                p["eps"],
                p["kx"],
                g,
                run,
                kappa=p["kappa"],
                shat=c.get("shat", 1.0),
                coll_freq=nu,
                collision=c.get("collision"),
            )
        elif c["kind"] == "iaw":
            te_ti, kx = (v, c["kx"]) if c["scan"] == "te_ti" else (c["te_ti"], v)
            d = iaw_deck(
                te_ti,
                kx,
                g,
                dict(dt=c["dt"], t_end=c["t_end"], print_dt=c["print_dt"]),
                q=c["q"],
                drift=c["drift"],
            )
        else:
            beta, kde = v
            kx = kde * math.sqrt(beta / MASS_E)
            period = 2.0 * math.pi * math.sqrt(beta * (1.0 + kde**2))
            # electron streaming limit of the explicit step, with margin
            dt = min(period / 200.0, 0.4 * (2.0 * math.pi / g["n_theta"]) * math.sqrt(MASS_E) / 3.0)
            d = kaw_deck(
                beta, kx, g, dict(dt=dt, t_end=c["periods"] * period, print_dt=period / 40.0)
            )
        out.append((rd, d, c["kind"]))
    return out


def run_case(
    name: str,
    grid: str,
    cores: int,
    backend: str = "cpu",
    host: str | None = None,
    gpus: tuple = (0,),
) -> None:
    """Write decks (plus t0 and m = 1 restart files) and run every scan point of a case."""
    if not os.environ.get("VALIDATION_RUNS"):
        raise RuntimeError("set VALIDATION_RUNS to the directory for run directories")
    dirs = []
    for rd, d, kind in case_jobs(name, grid):
        write_input(rd, d)
        write_t0_deck(rd, d)
        if kind in ("iaw", "kaw"):
            m1_start(rd, d, kind)
        dirs += [os.path.join(rd, "t0"), rd]
    if backend == "gpu":
        run_gpu_queue(dirs, host, gpus)
    else:
        run_many(dirs, cores=cores)
    with open(os.path.join(RUNS, name, grid, "BUILD"), "w", encoding="utf-8") as f:
        where = f", {host or 'local'} GPU {'/'.join(map(str, gpus))}" if backend == "gpu" else ""
        f.write(BUILDS[backend] + where + "\n")


def collect_case(name: str, grid: str) -> str:
    """Build the npz cache of a case from its run directories."""
    c = CASES[name]
    with open(os.path.join(RUNS, name, grid, "BUILD"), encoding="utf-8") as f:
        build = f.read().strip()
    jobs = case_jobs(name, grid)
    traces = []
    for rd, _, kind in jobs:
        if kind == "zonal":
            traces.append(zonal_trace(rd))
        else:
            traces.append(m1_trace(rd, 0 if kind == "iaw" else 1))
    vals = c["values"] if grid in ("base", "wide") else c["fine"]
    if c["scan"] == "eps_nu":
        scans = {"eps": [v[0] for v in vals], "nu": [v[1] for v in vals]}
    elif c["scan"] == "beta_kde":
        scans = {
            "beta": [v[0] for v in vals],
            "kde": [v[1] for v in vals],
            "kx": [v[1] * math.sqrt(v[0] / MASS_E) for v in vals],
        }
    else:
        scans = {c["scan"]: vals}
    d0 = jobs[0][1]
    ics = {
        "zonal": "ZF_TEST_MODE=1: ion h_x/F0 = 1e-6 J0(k_perp(theta) v_perp/Omega_i(theta)) at all theta "
        "(cgyro_init_h.F90:80-104); h_x is the gyrocentre g, H = h_x + (z/T) J0 phi",
        "iaw": "restart file: ion h_x/F0 = 1e-6 exp(i theta), electrons adiabatic",
        "kaw": "restart file: electron h_x/F0 = 1e-6 xi sqrt(2E) exp(i theta) (parallel current)",
    }
    meta = {
        "code": "CGYRO",
        "version": VERSION,
        "build": build,
        "case": name,
        "grid_label": grid,
        "grid": {k: d0[k] for k in ("N_THETA", "N_XI", "N_ENERGY", "E_MAX", "N_RADIAL")},
        "test_grid": True,
        "dt_gkw": [d["DELTA_T"] * SQRT2 for _, d, _ in jobs],
        "dissipation": "UP_THETA=1.0 NUP_THETA=3 (defaults), UP_RADIAL=0 in ZF mode",
        "decks": [rd for rd, _, _ in jobs],
        "geometry": "EQUILIBRIUM_MODEL=2 (MXH Miller), KAPPA as scanned else 1, DELTA=0, SHIFT=0, RMAJ=1, RMIN=eps",
        "conversions": "t_GKW = sqrt2 t_CGYRO (RMAJ=1); k rho_ref = sqrt2 b_u k_r rho_s, b_u = kappa/sqrt(1-eps^2)",
        "initial_condition": ics[c["kind"]],
        "y": {
            "zonal": "FSA phi (weight 1/B) / FSA phi(t=0)",
            "iaw": "phi projected on exp(i theta) / its t=0 value",
            "kaw": "A_par projected on exp(i theta) / its t=0 value",
        }[c["kind"]],
        "phi0": "t = 0 field from companion run t0/ (same deck, one step of DELTA_T 1e-7, PRINT_STEP 1)",
    }
    if c["kind"] == "zonal":
        meta["recurrence_note"] = (
            "velocity-grid recurrence: Z1 eps 0.1 conv shows onset t ~ 125 R/v_th at n_xi 64, "
            "~65 at n_xi 32; later for n_xi 96"
        )
        meta["convergence"] = (
            "Z1 eps 0.1 late mean (t 80-120): n_xi 64 n_energy 48 n_theta 64/96/128 = 0.095/0.0957/0.096; "
            "n_xi 32 n_theta 96 = 0.0975, n_xi 48 n_theta 96 = 0.0965; GAM late p-p needs n_energy 48 (0.015)"
        )
    if c["kind"] == "zonal" and "collision" in c:
        meta["collisions"] = (
            "COLLISION_MODEL=4 MOM_RESTORE=1 ENE_RESTORE=0 ENE_DIFFUSION=0 KPERP=0: "
            "nu_d = nu x^-3 [(1-1/(2x^2)) erf x + e^-x^2/(x sqrt pi)] (cgyro_init_collision.F90:120-138); "
            "nu_i(CGYRO) = sqrt2 pi n e^4 lnL/(m^1/2 T^3/2) = 1/tau_ii (cgyro_make_profiles.F90:140-146,243); "
            "NU_EE = sqrt2 coll_freq / sqrt(MASS_AE), MASS_AE = 2.7244e-4"
        )
    if c["kind"] == "iaw":
        meta["q"] = c["q"]
        meta["drifts"] = (
            "on"
            if c["drift"]
            else "off for ions (SCALE_INDEX=1, SCALE_DRIFT=0, cgyro_equilibrium.F90:262-274)"
        )
    if c["kind"] == "kaw":
        meta["beta"] = "BETAE_UNIT = beta_ref n_e T_e / b_u^2"
        meta["recurrence_t"] = [recurrence_time(t, y) for t, y in traces]
        meta["recurrence_note"] = (
            "envelope regrowth (velocity-grid recurrence of electron phase mixing), "
            "t in R/v_th; NaN = none detected; end fit windows before it"
        )
    suffix = "" if grid == "base" else f"_{grid}"
    path = os.path.normpath(os.path.join(DATA, c["group"], f"cgyro_{name}{suffix}.npz"))
    save_npz(path, traces, scans, meta)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    ap.add_argument("--grid", default="base", choices=["base", "fine", "wide"])
    ap.add_argument("--cores", type=int, default=16)
    ap.add_argument(
        "--gpu-host", default=None, help="ssh host of the GPU build (default: this machine)"
    )
    ap.add_argument("--gpus", type=int, nargs="+", default=[0])
    ap.add_argument("--collect", action="store_true")
    ap.add_argument(
        "--backend",
        choices=["cpu", "gpu"],
        default=None,
        help="default: the case's backend in CASES",
    )
    a = ap.parse_args()
    if not a.collect:
        run_case(
            a.case,
            a.grid,
            a.cores,
            a.backend or CASES[a.case].get("backend", "cpu"),
            a.gpu_host,
            tuple(a.gpus),
        )
    print(collect_case(a.case, a.grid))


if __name__ == "__main__":
    main()
