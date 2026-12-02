"""GENE 3.1 deck writer, runner, readers and case driver for the analytical validation suite.

Inputs are plain dicts in GKW units (lengths R_ref, velocities v_th = sqrt(2 T_ref / m_ref),
times R_ref / v_th, wavenumbers 1 / rho_ref with rho_ref = m_ref v_th / (e B_ref)).
GENE is run with L_ref = R_ref (major_R = 1), c_ref = sqrt(T_ref / m_ref) and
rho_GENE = c_ref / Omega_ref = rho_ref / sqrt(2), so:

- k_GENE = k_GKW / sqrt(2) (doc/gene.tex, section Normalizations: c_ref without sqrt(2)),
- t_GKW = t_GENE * sqrt(2), rate_GKW = rate_GENE / sqrt(2) (R/v_th = (R/c_ref) / sqrt(2)),
- beta_GENE = beta_GKW (both 8 pi n_ref T_ref / B_ref^2, doc/gene.tex key beta),
- coll_GENE = coll_freq_GKW / 2**1.5 (doc/gene.tex key coll: nu_c = pi lnL e^4 n L_ref / (2^1.5 T^2),
  GKW coll_freq = R_ref / (v_th tau_ii) = pi lnL e^4 n R_ref / T^2),
- R/L_n, R/L_T, masses, temperatures and charges carry over unchanged.

Usage:
    python gene.py --case z1 [--grid fine] [--cores 16]   # write decks, run, write the cache
    python gene.py --case z1 --collect                     # rebuild the cache from existing runs

Run directories go to $VALIDATION_RUNS/runs/gene, caches to DATA. GENE is licensed: the
binary given by $GENE_BIN_CPU or $GENE_BIN_GPU is only linked into a run directory, never copied.
"""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# gene binaries of the cpu and gpu builds, extra library and mpi paths, and the run-directory root
GENE_BIN = {"cpu": os.environ.get("GENE_BIN_CPU", ""), "gpu": os.environ.get("GENE_BIN_GPU", "")}
GENE_LIBRARY_PATH = os.environ.get("GENE_LIBRARY_PATH", "")
GENE_MPI_BIN = os.environ.get("GENE_MPI_BIN", "")
RUNS = os.path.join(os.environ.get("VALIDATION_RUNS", "."), "runs", "gene")
DATA = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../notebooks/validation/data")
)
SQ2 = np.sqrt(2.0)
MPI_FLAGS = os.environ.get("VALIDATION_MPI_FLAGS", "").split()

ION = {"name": "ions", "mass": 1.0, "charge": 1.0, "temp": 1.0, "dens": 1.0, "rln": 0.0, "rlt": 0.0}
ELECTRON = {
    "name": "electrons",
    "mass": 2.7244e-4,
    "charge": -1.0,
    "temp": 1.0,
    "dens": 1.0,
    "rln": 0.0,
    "rlt": 0.0,
}

GRIDS = {
    "base": {"nz": 32, "nv": 128, "nw": 16},
    "fine": {"nz": 48, "nv": 192, "nw": 24},
    "fine2": {"nz": 64, "nv": 192, "nw": 24},
}

IC_GAM = (
    "init_cond 'gam' (src/init_cond.F90:821-899 gaminit, velocity part add_fm 1603ff): "
    "f1 = g1 = (q/T) [(1 - Gamma0(b)) / Gamma0(b)] J0(k_perp v_perp / Omega) F_M, b = k_perp^2 m T / (q B)^2 "
    "= (k_perp rho_ref)^2 / 2, theta dependence only through k_perp(theta) and B(theta); quasi-neutrality then "
    "gives phi(theta) = 1 at t = 0"
)
IC_SW = (
    "init_cond 'sw' (src/init_cond.F90 StartWave): g1 = 0.1 exp(i z) F_M for every kinetic species (density only, "
    "no flow), ky = 0, the single kx"
)
PHI0_ZONAL = "phi(0) is GENE's field solve of the initial g1 (first field.dat record); y = FSA phi(t) / FSA phi(0), FSA with the GENE jacobian over z"
PHI0_MODE = "y = (1/nz) sum_z field(z, t) exp(-i z), GENE field units, not normalised; the t = 0 record is the field solve of the initial g1"
PITCH = (
    "collision_op 'pitch-only-intra': Landau test-particle operator with the Rosenbluth functions replaced by their "
    "v >> v_th,b limits F1 = 2x^2, F2 = -2x^2/3, F3 = 0, i.e. pitch-angle scattering only with nu_D ~ (v_th/v)^3, "
    "no energy scattering, i-i only (src/collisions_common.F90:446-500, src/collisions_landau_testpart.F90:270-370); "
    "coll_cons_model 'xu_rosenbluth' restores momentum and energy; coll_FLR F; coll_split_scheme RKCa (default)"
)

LANDAU = (
    "collision_op 'landau': linearised Landau-Boltzmann operator (pitch-angle and energy scattering, friction, "
    "doc/gene.tex collision_op), i-i only, coll_cons_model 'xu_rosenbluth' restores momentum and energy"
)

ZONAL = {"geometry": "circular", "ky": 0.0, "init_cond": "gam", "species": [ION]}
SLAB = {
    "geometry": "slab",
    "parscale": 1.0,
    "q": 1.0,
    "shat": 0.0,
    "ky": 0.0,
    "init_cond": "sw",
    "init_aux": {"init_aux_x": 0, "init_aux_y": 0, "init_aux_z": 1},
}
SLAB_NOTE = "GENE slab: B = 1, no drifts, jacobian = parscale = 1, so exp(i z) has k_par R_ref = 1; shat 0, ky 0"


def _e1(beta, kde):
    period = 2 * np.pi * np.sqrt(beta)
    return {
        "beta": beta,
        "kx": kde / np.sqrt(ELECTRON["mass"] / beta),
        "t_end": 20 * period,
        "dt_out": period / 40,
    }


# case table: fixed params (gkw units), scan values, a map value -> overrides, cache group and trace kind
CASES = {
    "z1": {
        "group": "zonal_gam",
        "scan": "eps",
        "values": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
        "fine": [0.10, 0.30],
        "params": dict(ZONAL, q=1.3, kx=0.025, t_end=150.0, dt_out=0.25),
        "vary": lambda v: {"eps": v},
        "kind": "zonal",
        "ic": IC_GAM,
    },
    "z2": {
        "group": "zonal_gam",
        "scan": "kx",
        "values": [0.0125, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0],
        "fine": [0.05, 1.2],
        "params": dict(ZONAL, q=1.4, eps=0.1, t_end=100.0, dt_out=0.25),
        "vary": lambda v: {"kx": v},
        "kind": "zonal",
        "ic": IC_GAM,
        "dt_safety": 0.4,
    },
    "z3": {
        "group": "zonal_gam",
        "scan": "kappa",
        "values": [1.0, 1.5, 2.0, 2.5, 3.0],
        "fine": [1.0, 2.0],
        "params": dict(
            ZONAL, geometry="miller", q=1.4, eps=0.1, shat=0.8, kx=0.01, t_end=150.0, dt_out=0.25
        ),
        "vary": lambda v: {"kappa": v},
        "kind": "zonal",
        "ic": IC_GAM,
    },
    "z4": {
        "group": "zonal_gam",
        "scan": "q",
        "values": [1.5, 2.0, 2.5, 3.0, 3.5],
        "fine": [2.0, 3.0],
        "params": dict(ZONAL, eps=0.1, kx=0.055, t_end=60.0, dt_out=0.1),
        "vary": lambda v: {"q": v},
        "kind": "zonal",
        "ic": IC_GAM,
    },
    "c1": {
        "group": "collisions",
        "scan": ("eps", "nu"),
        "values": [(0.1, 1e-3), (0.1, 2e-3), (0.2, 1e-3), (0.2, 2e-3)],
        "fine": [(0.1, 1e-3)],
        "params": dict(
            ZONAL,
            q=1.4,
            kx=0.01,
            dt_out=0.5,
            collision_op="pitch-only-intra",
            coll_cons_model="xu_rosenbluth",
        ),
        "vary": lambda v: {"eps": v[0], "coll_freq": v[1], "t_end": 1.2 / v[1]},
        "kind": "zonal",
        "ic": IC_GAM,
        "dt_safety": 0.4,
        "note": PITCH,
    },
    "c1full": {
        "group": "collisions",
        "scan": ("eps", "nu"),
        "values": [(0.1, 1e-3), (0.1, 2e-3), (0.2, 1e-3), (0.2, 2e-3)],
        "fine": [(0.1, 1e-3)],
        "params": dict(
            ZONAL,
            q=1.4,
            kx=0.01,
            dt_out=0.5,
            collision_op="landau",
            coll_cons_model="xu_rosenbluth",
        ),
        "vary": lambda v: {"eps": v[0], "coll_freq": v[1], "t_end": 1.2 / v[1]},
        "kind": "zonal",
        "ic": IC_GAM,
        "dt_safety": 0.4,
        "note": LANDAU,
    },
    # adiabatic electrons take t_e = t of the first species in gene; tau is set by ion charge z = tau, kx * z, n_i = 1/z
    "k1": {
        "group": "kinetic",
        "scan": "te_ti",
        "values": [1.0, 2.0, 3.0, 5.0, 10.0],
        "fine": [1.0, 5.0],
        "params": dict(SLAB, t_end=40.0, dt_out=0.02),
        "vary": lambda v: {"species": [dict(ION, charge=v, dens=1.0 / v)], "kx": 0.05 * v},
        "kind": "mode",
        "ic": IC_SW,
        "note": SLAB_NOTE + "; adiabatic electrons. GENE uses T_e = T_i of the first species "
        "(src/adiabatic_response_base.F90:120-123), so tau = Te/Ti is realised exactly by ion charge Z = tau and "
        "kx_GENE = Z * 0.05 / sqrt2 and n_i0 = n_e0 / Z (same k_perp rho_i and xi, dispersion 1/tau + Gamma0 (1 + xi Z(xi)) + 1 - Gamma0 = 0). "
        "GENE's Boltzmann term uses n_e0 = n_ref = 1, so n_i0 = 1/Z is needed; with n_i0 = 1 the result follows 1/Z^2 instead",
    },
    "k1kx": {
        "group": "kinetic",
        "scan": "kx",
        "values": [0.05, 0.3, 0.6, 1.0, 1.5],
        "fine": [0.3, 1.5],
        "params": dict(SLAB, species=[ION], t_end=40.0, dt_out=0.02),
        "vary": lambda v: {"kx": v},
        "kind": "mode",
        "ic": IC_SW,
        "note": SLAB_NOTE + "; adiabatic electrons, Te = Ti",
    },
    "e1": {
        "group": "electromagnetic",
        "scan": ("beta", "kde"),
        "values": [(b, k) for b in (2.7244e-4, 2.7244e-5) for k in (0.03, 0.1, 0.3, 1.0, 3.0)],
        "fine": [(2.7244e-4, 0.3), (2.7244e-5, 0.3)],
        "params": dict(SLAB, species=[ION, ELECTRON]),
        "vary": lambda v: _e1(*v),
        "kind": "mode",
        "field": 1,
        "ic": IC_SW,
        "grid_override": {"base": {"nv": 192}, "fine": {"nv": 256}},
        "note": SLAB_NOTE
        + "; kinetic ions and electrons, Te = Ti, A_par only (bpar F); kx rho_ref = kde / sqrt(m_e/beta); "
        "y = A_par projection (GENE units B_ref rho_ref rho*_ref), y_phi = phi projection",
    },
}

DEFAULTS = {
    "geometry": "circular",
    "q": 1.4,
    "eps": 0.1,
    "shat": 0.0,
    "kappa": 1.0,
    "delta": 0.0,
    "s_kappa": 0.0,
    "s_delta": 0.0,
    "drR": 0.0,
    "kx": 0.025,
    "ky": 0.0,
    "species": [ION],
    "beta": 0.0,
    "bpar": False,
    "coll_freq": 0.0,
    "collision_op": "none",
    "coll_cons_model": "",
    "t_end": 100.0,
    "dt": None,
    "nz": 32,
    "nv": 48,
    "nw": 16,
    "lv": 3.0,
    "lw": 9.0,
    "hyp_z": 0.0,
    "hyp_v": 0.0,
    "init_cond": "gam",
    "init_aux": {},
    "dt_out": 0.1,
    "parscale": 1.0,
    "ev_coll": None,
}


def _f(x):
    return f"{float(x):.10g}"


def _b(x):
    return ".t." if x else ".f."


def linear_deck(params):
    """Build a GENE linear flux-tube initial-value parameters file.

    One kx and one ky (ky = 0 gives a pure zonal run with ky0_ind = 0 and the kx set by
    kx_center). All dict entries are in GKW units and converted here.

    Args:
        params: dict overriding DEFAULTS; species entries take mass, charge, temp, dens,
            rln (R/L_n) and rlt (R/L_T); dt_out is the output interval in R/v_th.

    Returns:
        The parameters file content.
    """
    p = dict(DEFAULTS)
    p.update(params)
    kx = p["kx"] / SQ2
    ky = p["ky"] / SQ2
    t_end = p["t_end"] / SQ2
    zonal = ky == 0.0
    species = p["species"]

    box = [
        f"n_spec = {len(species)}",
        "nx0 = 1",
        "nky0 = 1",
        f"nz0 = {p['nz']}",
        f"nv0 = {p['nv']}",
        f"nw0 = {p['nw']}",
        f"lv = {_f(p['lv'])}",
        f"lw = {_f(p['lw'])}",
        f"kx_center = {_f(kx)}",
        "adapt_lx = .f.",
        "nexc = 0",
    ]
    if kx > 0:
        box.append(f"lx = {_f(2 * np.pi / kx)}")
    if zonal:
        box += ["kymin = 0.0", "ky0_ind = 0"]
    else:
        box += [f"kymin = {_f(ky)}"]

    dt = p["dt"]
    general = [
        "nonlinear = .f.",
        "comp_type = 'IV'",
        "timescheme = 'RK4'",
        "timelim = 86000",
        "ntimesteps = 100000000",
        f"simtimelim = {_f(t_end)}",
        "underflow_limit = -1.0",
        "overflow_limit = 1e30",
        f"beta = {_f(p['beta'])}",
        f"bpar = {_b(p['bpar'])}",
        "debye2 = 0.0",
        f"collision_op = '{p['collision_op']}'",
        f"coll = {_f(p['coll_freq'] / 2**1.5)}",
        f"init_cond = '{p['init_cond']}'",
        f"hyp_z = {_f(p['hyp_z'])}",
        f"hyp_v = {_f(p['hyp_v'])}",
    ]
    if p["coll_cons_model"]:
        general.append(f"coll_cons_model = '{p['coll_cons_model']}'")
    if dt is None:
        general.append("calc_dt = .t.")
    else:
        general += ["calc_dt = .f.", f"dt_max = {_f(dt / SQ2)}"]
        if p.get("ev_coll"):
            general += [f"ev_coll = {_f(p['ev_coll'])}", f"dt_vlasov = {_f(dt / SQ2)}"]
    for key, val in p["init_aux"].items():
        general.append(f"{key} = {_f(val)}")

    geo = p["geometry"]
    geometry = [
        f"magn_geometry = '{geo}'",
        f"q0 = {_f(p['q'])}",
        f"shat = {_f(p['shat'])}",
        "dpdx_term = 'gradB_eq_curv'",
        "dpdx_pm = 0.0",
    ]
    if not geo.startswith("slab"):
        geometry += ["sign_Ip_CW = 1", "sign_Bt_CW = 1"]
    if geo in ("circular", "s_alpha", "miller"):
        geometry += [f"trpeps = {_f(p['eps'])}", "major_R = 1.0", "minor_r = 1.0", "amhd = 0.0"]
    if geo == "miller":
        geometry += [
            f"kappa = {_f(p['kappa'])}",
            f"delta = {_f(p['delta'])}",
            f"s_kappa = {_f(p['s_kappa'])}",
            f"s_delta = {_f(p['s_delta'])}",
            f"drR = {_f(p['drR'])}",
            "zeta = 0.0",
            "s_zeta = 0.0",
            "drZ = 0.0",
        ]
    if geo.startswith("slab"):
        geometry += [f"parscale = {_f(p['parscale'])}", "major_R = 1.0"]

    in_out = [
        "diagdir = './'",
        "read_checkpoint = .f.",
        "write_checkpoint = .f.",
        "istep_field = ISTEP_FIELD",
        "istep_mom = 0",
        "istep_nrg = ISTEP_FIELD",
        "istep_omega = 0",
        "istep_vsp = 0",
        "istep_schpt = 0",
        "istep_energy = 0",
        "write_std = .t.",
    ]

    out = [
        "&parallelization",
        "n_procs_s = 1",
        "n_procs_x = 1",
        "n_procs_y = 1",
        "n_procs_z = -1",
        "n_procs_v = -1",
        "n_procs_w = -1",
        "/",
        "",
    ]
    for name, lines in (
        ("box", box),
        ("in_out", in_out),
        ("general", general),
        ("geometry", geometry),
    ):
        out += [f"&{name}"] + lines + ["/", ""]
    for s in species:
        out += (
            [
                "&species",
                f"name = '{s['name']}'",
                f"omn = {_f(s['rln'])}",
                f"omt = {_f(s['rlt'])}",
                f"mass = {_f(s['mass'])}",
                f"temp = {_f(s['temp'])}",
                f"dens = {_f(s['dens'])}",
                f"charge = {_f(s['charge'])}",
            ]
            + (["passive = .t."] if s.get("passive") else [])
            + ["/", ""]
        )
    out += ["&units", "/", ""]
    return "\n".join(out)


def write_deck(run_dir, params, istep_field=None):
    """Write parameters (and the dict as params.json) into run_dir.

    istep_field defaults to dt_out / dt when dt is given, else it is set after a dt probe.
    """
    os.makedirs(run_dir, exist_ok=True)
    text = linear_deck(params)
    if istep_field is None:
        p = dict(DEFAULTS)
        p.update(params)
        istep_field = max(1, int(round(p["dt_out"] / p["dt"]))) if p["dt"] else 10
    text = text.replace("ISTEP_FIELD", str(int(istep_field)))
    with open(os.path.join(run_dir, "parameters"), "w") as fh:
        fh.write(text)
    with open(os.path.join(run_dir, "params.json"), "w") as fh:
        json.dump(params, fh, indent=1, default=float)
    return run_dir


def run(run_dir, nproc=1, build="cpu", gpu=None, timeout=3600, background=False):
    """Run GENE in run_dir with mpiexec; build is 'cpu' or 'gpu' (Hopper only).

    Returns the Popen object when background, else the return code.
    """
    exe = os.path.join(run_dir, "gene")
    if not os.path.lexists(exe):
        if not GENE_BIN[build]:
            raise RuntimeError(f"set GENE_BIN_{build.upper()} to the GENE binary")
        # a link only: the licensed binary is never copied
        os.symlink(GENE_BIN[build], exe)
    env = dict(os.environ)
    if GENE_MPI_BIN:
        env["PATH"] = GENE_MPI_BIN + ":" + env.get("PATH", "")
    if GENE_LIBRARY_PATH:
        env["LD_LIBRARY_PATH"] = GENE_LIBRARY_PATH + ":" + env.get("LD_LIBRARY_PATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["MEMORY_PER_CORE"] = "4000"
    if build == "gpu":
        env.update(
            CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu), MEMORY_PER_CORE="60000"
        )
    cmd = ["timeout", str(int(timeout)), "mpiexec", "-n", str(nproc)] + MPI_FLAGS + ["./gene"]
    log = open(os.path.join(run_dir, "gene.log"), "w")
    proc = subprocess.Popen(
        cmd, cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
    )
    if background:
        return proc
    return proc.wait()


def probe_dt(run_dir, params, nproc=1, safety=0.8):
    """Run GENE's time-step estimate (calc_dt, no time loop).

    The probe uses hyp_z = 0, which makes GENE skip the time loop after printing its CFL
    estimates; dt is safety times the smallest positive collisionless estimate.

    Returns:
        dt in GKW units and GENE's max. collisional eigenvalue (GENE units, None without collisions).
    """
    probe = dict(params)
    probe.update(dt=None, hyp_z=0.0, t_end=1e-3)
    write_deck(run_dir, probe, istep_field=1)
    run(run_dir, nproc=nproc, timeout=600)
    lims, ev_coll = [], None
    with open(os.path.join(run_dir, "gene.log")) as fh:
        for line in fh:
            if "dt<" in line and "diffusion" not in line:
                val = float(line.split("dt<")[1].split()[0])
                if val > 0:
                    lims.append(val)
            if "max. collisional eigenvalue" in line:
                ev_coll = float(line.split("=")[1])
    return safety * min(lims) * SQ2, ev_coll


def read_parameters_dat(run_dir):
    """Parse the output parameters.dat into a flat dict of strings."""
    out = {}
    with open(os.path.join(run_dir, "parameters.dat")) as fh:
        for line in fh:
            if "=" in line and not line.lstrip().startswith("!"):
                key, val = line.split("=", 1)
                out[key.strip()] = val.strip()
    return out


def read_field(run_dir):
    """Read field.dat (Fortran sequential, double complex).

    Returns:
        t_gene (nt,) in L_ref / c_ref and fields (nt, n_fields, nz, nky, nx) complex.
    """
    pars = read_parameters_dat(run_dir)
    nx, nky, nz = int(pars["nx0"]), int(pars["nky0"]), int(pars["nz0"])
    nfld = int(pars.get("n_fields", "1"))
    raw = np.fromfile(os.path.join(run_dir, "field.dat"), dtype=np.uint8)
    ts, fs = [], []
    pos, ncell = 0, nx * nky * nz
    while pos + 16 <= raw.size:
        n = int(raw[pos : pos + 4].view(np.int32)[0])
        if pos + 8 + n > raw.size:
            break
        ts.append(raw[pos + 4 : pos + 4 + n].view(np.float64)[0])
        pos += 8 + n
        snap = []
        for _ in range(nfld):
            n = int(raw[pos : pos + 4].view(np.int32)[0])
            if pos + 8 + n > raw.size or n != 16 * ncell:
                snap = None
                break
            arr = raw[pos + 4 : pos + 4 + n].view(np.complex128)
            snap.append(arr.reshape(nz, nky, nx))
            pos += 8 + n
        if snap is None:
            ts.pop()
            break
        fs.append(np.stack(snap))
    ts, fs = np.array(ts), np.array(fs)
    # drop the off-grid final record written at simtimelim
    if len(ts) > 2 and not np.isclose(ts[-1] - ts[-2], ts[1] - ts[0], rtol=1e-6):
        ts, fs = ts[:-1], fs[:-1]
    return ts, fs


def read_geometry(run_dir):
    """Read the <magn_geometry> geometry file: 16 columns per z point (gxx .. dxdZ)."""
    pars = read_parameters_dat(run_dir)
    geo = pars["magn_geometry"].strip("'\"")
    nz = int(pars["nz0"])
    path = os.path.join(run_dir, geo)
    if not os.path.exists(path):
        path = path + ".dat"
    with open(path) as fh:
        lines = fh.read().splitlines()
    rows = []
    for line in lines:
        vals = line.split()
        if len(vals) == 16:
            try:
                rows.append([float(v) for v in vals])
            except ValueError:
                pass
    tab = np.array(rows[-nz:])
    names = [
        "gxx",
        "gxy",
        "gxz",
        "gyy",
        "gyz",
        "gzz",
        "B",
        "dBdx",
        "dBdy",
        "dBdz",
        "jac",
        "R",
        "phi",
        "Z",
        "dxdR",
        "dxdZ",
    ]
    return {k: tab[:, i] for i, k in enumerate(names)}


def z_grid(nz):
    return -np.pi + 2 * np.pi * np.arange(nz) / nz


def zonal_trace(run_dir, field=0):
    # flux-surface averaged field of the single kx, ky mode vs time in gkw units
    t, f = read_field(run_dir)
    jac = read_geometry(run_dir)["jac"]
    y = (f[:, field, :, 0, 0] * jac[None, :]).sum(axis=1) / jac.sum()
    return t * SQ2, y


def mode_trace(run_dir, m=1, field=0):
    # projection of a field on exp(i m z) (z the gene parallel coordinate) vs time
    t, f = read_field(run_dir)
    nz = f.shape[2]
    w = np.exp(-1j * m * z_grid(nz)) / nz
    return t * SQ2, (f[:, field, :, 0, 0] * w[None, :]).sum(axis=1)


def meta(run_dirs, extra=None):
    """Collect a meta dict (version, build, grid, dt, decks) from finished runs."""
    first = read_parameters_dat(run_dirs[0])
    with open(os.path.join(run_dirs[0], "params.json")) as fh:
        inp = json.load(fh)
    out = {
        "code": "GENE",
        "version": "3.1 (release-3.1 HEAD 30fee7166)",
        "build": "CPU gfortran, double precision, hub build-cpu",
        "grid": {k: first.get(k) for k in ("nx0", "nky0", "nz0", "nv0", "nw0", "lv", "lw")},
        "dt_gene": first.get("dt_max"),
        "dt_gkw": float(first.get("dt_max", "nan")) * SQ2,
        "hyp_z": inp.get("hyp_z", DEFAULTS["hyp_z"]),
        "hyp_v": inp.get("hyp_v", DEFAULTS["hyp_v"]),
        "decks": [os.path.abspath(d) for d in run_dirs],
        "conversions": "k_GENE = k_GKW/sqrt2; t_GKW = t_GENE*sqrt2; beta same; coll_GENE = coll_freq_GKW/2^1.5; L_ref = R_ref",
    }
    if extra:
        out.update(extra)
    return out


def case_params(case, value, grid):
    """Full GKW-unit parameter dict of one scan point of a case on grid 'base' or 'fine'."""
    c = CASES[case]
    p = dict(c["params"])
    p.update(GRIDS[grid])
    p.update(c.get("grid_override", {}).get(grid, {}))
    p.update(c["vary"](value))
    return p


def _tags(case, grid):
    c = CASES[case]
    vals = c["values"] if grid == "base" else c["fine"]
    return vals, [os.path.join(RUNS, case, f"{grid}_{i:02d}") for i in range(len(vals))]


def run_case(case, grid="base", cores=16, ranks=2):
    """Probe dt for every scan point, use the smallest for all, run the points in parallel.

    Args:
        case: key of CASES.
        grid: 'base' or 'fine'.
        cores: CPU cores to use in total.
        ranks: MPI ranks per run.

    Returns:
        The run directories.
    """
    if not os.environ.get("VALIDATION_RUNS"):
        raise RuntimeError("set VALIDATION_RUNS to the directory for run directories")
    c = CASES[case]
    vals, dirs = _tags(case, grid)
    params = [case_params(case, v, grid) for v in vals]
    safety = c.get("dt_safety", 0.8)
    probes = [
        probe_dt(os.path.join(RUNS, case, f"probe_{grid}_{i:02d}"), p, safety=safety)
        for i, p in enumerate(params)
    ]
    dt = min(pr[0] for pr in probes)
    for p, d, pr in zip(params, dirs, probes):
        p["dt"] = dt
        p["ev_coll"] = pr[1]
        write_deck(d, p)
    with ThreadPoolExecutor(max(1, cores // ranks)) as ex:
        rcs = list(ex.map(lambda d: run(d, nproc=ranks, timeout=4 * 3600), dirs))
    for d, rc in zip(dirs, rcs):
        print(case, d, "rc", rc, flush=True)
    return dirs


def _stack(traces):
    """Pad traces to a common length; t is 1D when all samplings agree, else (nscan, nt) NaN-padded."""
    n = max(len(t) for t, _ in traces)
    y = np.full((len(traces), n), np.nan + 1j * np.nan)
    tt = np.full((len(traces), n), np.nan)
    for i, (ti, yi) in enumerate(traces):
        y[i, : len(yi)] = yi
        tt[i, : len(ti)] = ti
    longest = tt[int(np.argmax([len(t) for t, _ in traces]))]
    same = all(np.allclose(ti, longest[: len(ti)]) for ti, _ in traces)
    return (longest if same else tt), y


def collect(case, grid="base"):
    """Build the npz cache of a case from its run directories; returns the cache path."""
    c = CASES[case]
    vals, dirs = _tags(case, grid)
    field = c.get("field", 0)
    if c["kind"] == "zonal":
        traces = []
        for d in dirs:
            t, y = zonal_trace(d, field)
            traces.append((t, y / y[0]))
        arrays = {}
    else:
        traces = [mode_trace(d, m=1, field=field) for d in dirs]
        arrays = {}
        if field != 0:
            arrays["y_phi"] = _stack([mode_trace(d, m=1, field=0) for d in dirs])[1]
    t, y = _stack(traces)
    scan = c["scan"]
    if isinstance(scan, tuple):
        scans = {k: np.array([v[i] for v in vals]) for i, k in enumerate(scan)}
    else:
        scans = {scan: np.array(vals)}
    info = meta(
        dirs,
        {
            "case": case,
            "grid_label": grid if grid != "base" else "base (test grid)",
            "hyperdiffusion": "hyp_z 0, hyp_v 0 (none)",
            "timescheme": "RK4, fixed dt = %.2f x smallest GENE CFL estimate, same dt for all scan points"
            % c.get("dt_safety", 0.8),
            "initial_condition": c["ic"],
            "phi0": PHI0_ZONAL if c["kind"] == "zonal" else PHI0_MODE,
            "note": c.get("note", ""),
        },
    )
    name = case if grid == "base" else f"{case}_{grid}"
    path = os.path.join(DATA, c["group"], f"gene_{name}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, t=t, y=y, meta=json.dumps(info), **scans, **arrays)
    print("saved", path, y.shape, flush=True)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run a GENE analytical validation case and write its npz cache."
    )
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    ap.add_argument("--grid", default="base", choices=sorted(GRIDS))
    ap.add_argument("--cores", type=int, default=16)
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument(
        "--collect", action="store_true", help="only rebuild the cache from existing run dirs"
    )
    args = ap.parse_args(argv)
    os.umask(0o077)
    if not args.collect:
        run_case(args.case, args.grid, args.cores, args.ranks)
    collect(args.case, args.grid)


if __name__ == "__main__":
    main()
