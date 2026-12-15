"""Dataset output: one run folder of the unified data schema of neugk-jax per trajectory.

A trajectory is the run folder ``<root>/<run_id>/`` (:mod:`gyaradax.io.schema`)::

    conditions.json, manifest.json   what was simulated and how; every metadata value has its place
    diagnostics.npz                  per-frame fluxes and spectra, moments, grids
    fields/f/NNNNNN.<bits>.bin       df in real space, (re/im, species, vpar, mu, s, x, y)
    fields/phi/NNNNNN.f32.bin        phi in real space, (re/im, x, s, y), every ky mode, float32
    restart/state.npz                df (complex64, or complex128) and solver state of the last frame
    restart/config.yaml              the config of the leg that wrote it
    linear/                          from a linear run of the config: the final df (the eigenmode) and its phi
                                     in spectral space (linear.bin, linear_poten.bin, float32) and
                                     diagnostics.npz

``bits`` (df frames) is ``zstd16`` (bfloat16 values byte-shuffled and zstd-compressed in 4 MiB chunks behind
a 4 KiB header, ``neugk_jax.dataset.zframe`` v1), ``bf16`` (the raw values) or ``f32`` (unrounded float32);
the metadata records the precision as ``quantization``. The documents are rewritten after every frame and
``manifest.json`` last, so the folder is consistent between frames. The df / phi statistics are computed
from the stored frames once the run ends (:func:`write_statistics`). Every leg replaces the restart state at
its end, so ``gyaradax run RUN_FOLDER`` extends the trajectory without the run directory; a leg that
continues past the end of the config of frame 0 sets ``extension_start``.

With ``frames=False`` (``--dataset-frames none``) no frame files are written: the statistics are
accumulated frame by frame from the same rounded values, and the accumulator is kept with every snapshot
of the run directory (``dataset_stats_NNNNNN.npz``, by solver step) and in ``restart/state.npz``; the
metadata flags ``frames_dropped`` (the date) and ``frames_dropped_count``. :func:`cut_head` moves the
first frames of a finished trajectory to ``removed``; :func:`mark_final` marks a trajectory that ends early
by design (``outcome.final``).
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import struct
import warnings
from typing import Any, Callable, Optional

import numpy as np
import yaml

from gyaradax.io.schema import FLUX_LABELS, RUN_ID, read_run, write_run

# geometry entries of the kinetic dataset (neugk_jax.dataset.preprocess.kinetic_geometry)
GEOMETRY_KEYS = ("kxrh", "krho", "intvp", "vpgr", "intmu", "mugr", "ints", "bn", "bt_frac", "rfun", "efun",
                 "little_g", "mas", "tmp", "de", "signz", "vthrat", "d2X", "signB", "parseval")

RESUME_DIR = "restart"
STATE_FIELDS = ("time", "step", "accumulated_norm_factor", "window_start_amp", "last_growth_rate")
RESUME_DTYPES = {"f32": np.complex64, "f64": np.complex128}
LINEAR_FILES = ("linear.bin", "linear_poten.bin")
LINEAR_SAVED = "eigenmode"

# zstd16 shard layout (neugk_jax.dataset.zframe v1)
MAGIC, VERSION, ALIGN, CHUNK_BYTES = b"NGKZ", 1, 4096, 4 << 20
_FIXED = struct.Struct("<4sIIQQQ")


def trajectory_path(root: str, name: str) -> str:
    return os.path.join(root, name)


def resume_path(traj: str) -> str:
    return os.path.join(traj, RESUME_DIR, "state.npz")


def is_trajectory(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "manifest.json"))


def frame_bits(traj: str) -> str:
    d = os.path.join(traj, "fields", "f")
    names = sorted(os.listdir(d)) if os.path.isdir(d) else []
    return names[0].split(".")[-2] if names else "zstd16"


def frame_path(traj: str, kind: str, index: int, bits: str) -> str:
    """Path of frame ``index`` of ``kind`` (``timestep``: the df, ``poten``: phi)."""
    if kind == "poten":
        return poten_path(traj, index)
    return os.path.join(traj, "fields", "f", f"{int(index):06d}.{bits}.bin")


def poten_path(traj: str, index: int) -> str:
    return os.path.join(traj, "fields", "phi", f"{int(index):06d}.f32.bin")


def _atomic_write(path: str, data: bytes) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def zstd16_encode(payload: np.ndarray, level: int = 1) -> bytes:
    """``.zstd16`` bytes of a bf16 payload: per 4 MiB chunk byte-shuffled, one zstd frame each."""
    from compression import zstd

    raw = np.ascontiguousarray(payload).view(np.uint8).ravel()
    chunks = [
        zstd.compress(np.ascontiguousarray(raw[i : i + CHUNK_BYTES].reshape(-1, 2).T).tobytes(), level)
        for i in range(0, raw.size, CHUNK_BYTES)
    ]
    start = -(-(_FIXED.size + 8 * (len(chunks) + 1)) // ALIGN) * ALIGN
    offsets = np.cumsum([start] + [len(c) for c in chunks], dtype=np.uint64)
    head = _FIXED.pack(MAGIC, VERSION, 2, raw.size, CHUNK_BYTES, len(chunks)) + offsets.tobytes()
    return head.ljust(start, b"\0") + b"".join(chunks)


def zstd16_decode(buf: bytes) -> np.ndarray:
    """bf16 bit patterns (uint16) of a ``.zstd16`` shard."""
    from compression import zstd

    magic, version, elem, raw_bytes, chunk, n = _FIXED.unpack_from(buf, 0)
    if magic != MAGIC or version != VERSION or elem != 2:
        raise IOError(f"not a zstd16 v{VERSION} shard (magic {magic!r}, version {version})")
    offsets = np.frombuffer(buf, dtype=np.uint64, count=n + 1, offset=_FIXED.size)
    out = np.empty(raw_bytes, np.uint8)
    for i in range(n):
        dst = out[i * chunk : min((i + 1) * chunk, raw_bytes)]
        dec = np.frombuffer(zstd.decompress(buf[int(offsets[i]) : int(offsets[i + 1])]), np.uint8)
        dst[:] = dec.reshape(2, -1).T.ravel()
    return out.view(np.uint16)


def read_frame(path: str, shape) -> np.ndarray:
    """float32 values of a stored frame."""
    with open(path, "rb") as fh:
        buf = fh.read()
    if not path.endswith((".zstd16.bin", ".bf16.bin")):
        return np.frombuffer(buf, np.float32).reshape(shape)
    bits = zstd16_decode(buf) if path.endswith(".zstd16.bin") else np.frombuffer(buf, np.uint16)
    return (bits.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def _write_frame(path: str, bf16_bits: np.ndarray, bits: str) -> None:
    payload = np.ascontiguousarray(bf16_bits)
    _atomic_write(path, zstd16_encode(payload) if bits == "zstd16" else payload.tobytes())


def _to_bf16_bits(x) -> np.ndarray:
    import jax.numpy as jnp

    return np.asarray(jnp.asarray(x).astype(jnp.bfloat16)).view(np.uint16).ravel()


def df_to_real(df):
    """Real-space ``(re/im, ..., x, y)`` float32 of a spectral df (kx centred, ky one-sided)."""
    import jax.numpy as jnp

    phys = jnp.fft.ifftn(jnp.fft.fftshift(df, axes=-2), axes=(-2, -1), norm="forward")
    return jnp.stack([phys.real, phys.imag]).astype(jnp.float32)


def real_to_df(frame):
    """Spectral complex64 df of a real-space ``(re/im, ..., x, y)`` frame (inverse of ``df_to_real``)."""
    import jax
    import jax.numpy as jnp

    x = jnp.asarray(frame, jnp.float32)
    spec = jnp.fft.fftn(jax.lax.complex(x[0], x[1]), axes=(-2, -1), norm="forward")
    return jnp.fft.ifftshift(spec, axes=-2)


def df_frame(df):
    """The stored df frame as a bf16 array: the spectrum rounded to bf16, then ``df_to_real``."""
    import jax
    import jax.numpy as jnp

    df = jnp.asarray(df)
    spec = jax.lax.complex(*(x.astype(jnp.bfloat16).astype(jnp.float32) for x in (df.real, df.imag)))
    return df_to_real(spec).astype(jnp.bfloat16)


def df_frame_bits(df) -> np.ndarray:
    return np.asarray(df_frame(df)).view(np.uint16).ravel()


def _rel_err(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-300))


def quantization_loss(df, frame, integrals: Optional[Callable] = None) -> dict:
    """Per-frame bf16 loss: phi and fluxes recomputed from the stored df against the exact ones.

    ``integrals`` maps a spectral df to ``(phi, fluxes)``; it runs on ``df`` and on the df of
    ``frame``, so the errors hold the quantization alone. Without it the df entries are nan.
    """
    import jax.numpy as jnp

    if integrals is None:
        return {"quant_phi_df_err": np.nan, "quant_flux_err": np.nan}
    phi_ref, flux_ref = integrals(df)
    phi_q, flux_q = integrals(real_to_df(frame).astype(jnp.asarray(df).dtype))
    ref, q = (np.asarray(f, np.float64).reshape(-1) for f in (flux_ref, flux_q))
    scale = np.abs(ref)
    # channels zero to round-off (e.g. the adiabatic particle flux) have no relative error
    with np.errstate(divide="ignore", invalid="ignore"):
        flux_err = np.where(scale > 1e-12 * scale.max(initial=0.0), (q - ref) / scale, np.nan)
    return {"quant_phi_df_err": _rel_err(phi_q, phi_ref), "quant_flux_err": flux_err}


def phi_to_real(phi) -> np.ndarray:
    """Real ``(x, s, y)`` float32 of a spectral phi ``(s, kx, ky)`` (complex64 transform, as neugk)."""
    spec = np.moveaxis(np.asarray(phi), 0, 1).astype(np.complex64)
    nkx, _, nky = spec.shape
    real = np.fft.irfftn(np.fft.ifftshift(spec, axes=0), axes=(0, 2), norm="forward", s=(nkx, nky))
    return real.astype(np.float32)


def phi_to_reim(phi) -> np.ndarray:
    """``(re/im, x, s, y)`` float32 of a spectral phi ``(s, kx, ky)``, every ky mode (neugk ``phi_c``)."""
    spec = np.moveaxis(np.asarray(phi), 0, 1).astype(np.complex128)
    phys = np.fft.ifftn(np.fft.ifftshift(spec, axes=0), axes=(0, 2), norm="forward")
    return np.stack([phys.real, phys.imag]).astype(np.float32)


def reim_to_phi(frame) -> np.ndarray:
    """Spectral phi ``(s, kx, ky)`` of a ``(re/im, x, s, y)`` frame (inverse of ``phi_to_reim``)."""
    x = np.asarray(frame, np.float64)
    spec = np.fft.fftshift(np.fft.fftn(x[0] + 1j * x[1], axes=(0, 2), norm="forward"), axes=0)
    return np.moveaxis(spec, 1, 0)


PHI_LAYOUT = "reim"


def load_metadata(traj: str) -> Optional[dict]:
    """Flat metadata of a run folder, or None without one."""
    return read_run(traj)[0] if is_trajectory(traj) else None


def write_metadata(traj: str, meta: dict) -> dict:
    """Rewrite the documents of ``traj`` with the flat ``meta``, keeping its first config and removed frames."""
    _, pruned, config = read_run(traj)
    write_run(traj, meta, config, pruned)
    return meta


class RunningStats:
    """Elementwise running mean / var / min / max with the neugk prior (count 1e-4, variance 1)."""

    def __init__(self, prior_count: float = 1e-4):
        self.count = prior_count
        self.mean = self.var = self.min = self.max = None

    def merge(self, mean, var, mn, mx, count: float = 1.0) -> None:
        mean, var = np.asarray(mean, np.float64), np.asarray(var, np.float64)
        if self.mean is None:
            self.mean, self.var = np.zeros(mean.shape), np.ones(mean.shape)
            self.min, self.max = np.full(mean.shape, np.inf), np.full(mean.shape, -np.inf)
        new = self.count + count
        delta = mean - self.mean
        m2 = self.var * self.count + var * count + delta**2 * (self.count * count / new)
        self.mean = self.mean + delta * (count / new)
        self.var = m2 / new
        self.min = np.minimum(self.min, np.asarray(mn, np.float64))
        self.max = np.maximum(self.max, np.asarray(mx, np.float64))
        self.count = new

    def push(self, x) -> None:
        x = np.asarray(x, np.float64)
        self.merge(x, np.zeros_like(x), x, x, 1.0)

    def state(self, prefix: str) -> dict:
        if self.mean is None:
            return {f"{prefix}_count": np.array(self.count)}
        return {f"{prefix}_{k}": np.asarray(getattr(self, k), np.float64) for k in ("count", "mean", "var", "min", "max")}

    @classmethod
    def from_state(cls, z, prefix: str) -> "RunningStats":
        r = cls()
        r.count = float(z[f"{prefix}_count"])
        if f"{prefix}_mean" in z:
            r.mean, r.var, r.min, r.max = (np.asarray(z[f"{prefix}_{k}"]) for k in ("mean", "var", "min", "max"))
        return r

    def moments(self, prefix: str) -> dict:
        var = np.asarray(self.var)
        out = {"mean": self.mean, "var": var, "std": np.sqrt(var), "min": self.min, "max": self.max}
        return {f"{prefix}_{k}": np.asarray(v, np.float32) for k, v in out.items()}




def _coll_freq(params: Any, ion: int) -> float:
    """Ion-ion collision prefactor Gamma^(i/i) of a collisional run (the design coll_freq), 0 without collisions."""
    if not getattr(params, "collisions", False):
        return 0.0
    from gyaradax.operators.collisions import collision_frequencies

    _, gamma = collision_frequencies(params)
    return float(np.asarray(gamma)[ion, ion])


def _static_metadata(geometry: dict, params: Any, config_path: str) -> dict:
    kinetic = not params.adiabatic_electrons
    resolution = tuple(len(np.asarray(geometry[k])) for k in ("intvp", "intmu", "ints", "kxrh", "krho"))
    geom = {k: np.array(geometry[k], np.float64) for k in GEOMETRY_KEYS}
    # the neugk flux kernel weights ints twice, so ky > 0 carries 2 * ns
    geom["parseval"][1:] *= len(geom["ints"])
    geom["adiabatic"] = np.array(0.0 if kinetic else 1.0)
    geom["beta"] = np.array(float(getattr(params, "beta", 0.0)))
    geom["nlapar"] = np.array(1.0 if getattr(params, "nlapar", False) else 0.0)
    geom["nlbpar"] = np.array(1.0 if getattr(params, "nlbpar", False) else 0.0)
    signz = np.atleast_1d(np.asarray(params.signz, dtype=np.float64))
    tmp = np.atleast_1d(np.asarray(params.tmp, dtype=np.float64))
    rlt = np.atleast_1d(np.asarray(params.rlt, dtype=np.float64))
    rln = np.atleast_1d(np.asarray(params.rln, dtype=np.float64))
    n_species = len(signz) if kinetic else 1
    ion = int(np.argmax(signz > 0))
    elec = int(np.argmax(signz < 0)) if kinetic else -1
    names = {ion: "ion", elec: "electron"}
    # the kinetic species; adiabatic electrons carry no species entry
    kept = slice(None) if kinetic else [ion]
    meta = {
        "simulation_code": "gyaradax",
        "source_config": os.path.abspath(config_path),
        "ds": float(geom["ints"][0]),
        "resolution": resolution,
        "df_shape": (2, n_species, *resolution),
        "phi_shape": (resolution[3], resolution[2], resolution[4]),
        "axis_order": "df: (re/im, species, vpar, mu, s, x, y); phi: (x, s, y); x, y real space",
        "channel_layout": "reim_species",
        "quantization": "bf16",
        "real_space_convention": "ifftn(fftshift(spec, axes=kx), axes=(kx, ky), norm='forward')",
        "n_species": n_species,
        "species": tuple(names.get(i, f"s{i}") for i in range(n_species)),
        "ion_species_index": ion,
        "electron_species_index": elec,
        "ion_temp_grad": np.array([rlt[ion]]),
        "density_grad": np.array([rln[ion]]),
        "electron_temp_grad": np.array([rlt[elec]]) if kinetic else np.zeros(1),
        "temp_ratio": np.array([tmp[elec] / tmp[ion]]) if kinetic else np.ones(1),
        "rlt": rlt[kept],
        "rln": rln[kept],
        "tmp": tmp[kept],
        "ion_temp": np.array([tmp[ion]]),
        "s_hat": np.array([float(params.shat)]),
        "q": np.array([float(params.q)]),
        "eps": np.array([float(params.eps)]),
        "coll_freq": np.array([_coll_freq(params, ion)]),
        "geometry": geom,
        "flux_labels": FLUX_LABELS,
        # df moments are pooled over (vpar, s, x, y): one value per (re/im, species, mu)
        "df_stats_agg_axes": (2, 4, 5, 6),
    }
    if kinetic:
        meta["electron_temp"] = np.array([tmp[elec]])
    return meta




# per-frame metadata; the quant_* entries track the bf16 loss (quantization_loss)
SERIES_KEYS = ("timesteps", "solver_steps", "flux", "kyspec", "kxspec", "growth",
               "quant_phi_df_err", "quant_flux_err", "fluxspec")
# per-frame keys outside the series that an extension carries on
CARRIED_PER_FRAME = ("phi_source_frames", "thinned_from")
ACC_FILE = "dataset_stats_{:06d}.npz"


def _read_config(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def _config_ended(cfg: dict, t_last: float, step_last: int) -> bool:
    """Whether a run at time ``t_last`` / step ``step_last`` has reached the end its config asks for."""
    solver = cfg.get("solver") or {}
    t_end, dump_dt = solver.get("t_end"), solver.get("dump_dt")
    if t_end is not None and dump_dt:
        return float(t_last) >= float(t_end) - 1e-9 * float(dump_dt)
    n_steps = int(solver.get("n_steps") or 0)
    return n_steps > 0 and int(step_last) >= n_steps


def _save_npz(path: str, arrays: dict) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _acc_state(acc: dict) -> dict:
    return {k: v for name, r in acc.items() for k, v in r.state(f"stats_{name}").items()}


def _acc_from(z) -> dict:
    return {name: RunningStats.from_state(z, f"stats_{name}") for name in ("df", "phi")}


def _acc_moments(acc: dict) -> dict:
    return {**acc["df"].moments("df"), **acc["phi"].moments("phi")}


class DatasetWriter:
    """Appends one quantized frame per call to a run folder of the unified data schema.

    ``name`` is the run id, the folder name. ``start_step`` is the solver step the run starts from: frames of
    a previous leg past that step (a resume from an older snapshot) are dropped, earlier ones are kept and
    the new frames continue their numbering. A run from step 0 refuses the run folder of another run directory
    (its ``source_config``). ``finalize``
    computes the statistics of the frames from time ``stats_from`` on. ``write_resume`` replaces the restart
    state, with df in ``resume_dtype`` (f32 or f64). ``frames=False`` writes no frame files and accumulates
    the statistics while the run goes.
    """

    def __init__(self, root: str, name: str, geometry: dict, params: Any, config_path: str,
                 bits: str = "zstd16", start_step: int = 0, stats_from: float = 0.0,
                 resume_dtype: str = "f32", frames: bool = True):
        if bits not in ("zstd16", "bf16", "f32"):
            raise ValueError(f"dataset bits must be zstd16, bf16 or f32, got {bits!r}")
        if resume_dtype not in RESUME_DTYPES:
            raise ValueError(f"resume dtype must be one of {sorted(RESUME_DTYPES)}, got {resume_dtype!r}")
        m = RUN_ID.match(name)
        if m is None or (m.group(1) == "a") != bool(params.adiabatic_electrons):
            kind = "adiabatic, av<generation>_NNNNN" if params.adiabatic_electrons else "kinetic, kv<generation>_NNNNN"
            raise ValueError(f"dataset name {name!r} is not a run id of this run ({kind})")
        self.path = trajectory_path(root, name)
        self.bits = bits
        self.stats_from = float(stats_from)
        self.resume_dtype = resume_dtype
        self.config_path = config_path
        self.run_dir = os.path.dirname(os.path.abspath(config_path))
        self.frames = bool(frames)
        self.static = _static_metadata(geometry, params, config_path)
        self.static["quantization"] = "f32" if bits == "f32" else "bf16"
        self.static.update(phi_layout=PHI_LAYOUT, phi_source="solver_exact")
        self.series: dict[str, list] = {k: [] for k in SERIES_KEYS}
        # an extended trajectory keeps every key of its metadata; the per-frame ones go on per new frame
        self.carried: dict[str, Any] = {}
        self.pruned: Optional[dict] = None
        self.first_config = _read_config(config_path)
        keep = n_old = 0
        if os.path.islink(self.path):
            raise FileExistsError(f"{self.path} is a symlink; choose another dataset name")
        if is_trajectory(self.path):
            old, self.pruned, self.first_config = read_run(self.path)
            if int(start_step) == 0 and old.get("source_config") != self.static["source_config"]:
                raise FileExistsError(f"{self.path} holds the run of {old.get('source_config')}; choose another dataset name")
            keep = int(np.sum(np.asarray(old["solver_steps"]) <= start_step))
            if keep and ("frames_dropped" in old) == self.frames:
                stored = "no frame files" if self.frames else "frame files"
                raise ValueError(f"{self.path} has {stored}; continue it with --dataset-frames {'all' if not self.frames else 'none'}")
            for k in self.series:
                if k == "fluxspec" and k not in old:
                    # trajectories written before the heat-flux spectrum: nan for their frames
                    shape = (self.static["n_species"], np.shape(old["kyspec"])[-1])
                    self.series[k] = [np.full(shape, np.nan)] * keep
                    continue
                self.series[k] = list(np.asarray(old[k])[:keep])
            n_old = len(old["timesteps"])
            for k, v in old.items():
                if k in self.series or k == "frames_dropped_count":
                    continue
                if k in CARRIED_PER_FRAME and len(np.atleast_1d(v)) == n_old:
                    v = np.asarray(v)[:keep]
                self.carried[k] = v
            self.static["source_config"] = old.get("source_config", self.static["source_config"])
            if "phi_source" in old and "phi_source_frames" not in old:
                self.carried["phi_source_frames"] = np.array([str(old["phi_source"])] * keep)
        elif os.path.isdir(self.path) and set(os.listdir(self.path)) - {"linear"}:
            raise FileExistsError(f"{self.path} exists and is not a run folder; choose another dataset name")
        for k in self.static:
            self.carried.pop(k, None)
        if not self.frames:
            self.static["frames_dropped"] = str(self.carried.pop("frames_dropped", None) or datetime.date.today().isoformat())
        ext = self.carried.get("extension_start")
        if ext is None or int(ext) >= keep:
            self.carried.pop("extension_start", None)
            if keep and _config_ended(self.first_config, self.series["timesteps"][-1], self.series["solver_steps"][-1]):
                self.carried["extension_start"] = keep
        outcome = self.carried.get("outcome")
        if isinstance(outcome, dict) and outcome.get("final"):
            # a new leg continues a trajectory marked final: it is no longer
            self.carried["outcome"] = {**outcome, "final": False}
        os.makedirs(self.path, exist_ok=True)
        self.acc = {k: RunningStats() for k in ("df", "phi")}
        if not self.frames and keep:
            self.acc = self._load_acc(int(self.series["solver_steps"][-1]))
        bits = frame_bits(self.path)
        for i in range(keep, n_old):
            for path in (frame_path(self.path, "timestep", i, bits), poten_path(self.path, i)):
                if os.path.exists(path):
                    os.remove(path)
        # temp files of a killed writer
        for d, _, names in os.walk(self.path):
            for n in names:
                if re.search(r"\.tmp\d+$", n):
                    os.remove(os.path.join(d, n))

    def _load_acc(self, step: int) -> dict:
        """The statistics accumulator after the frame at solver step ``step``."""
        path = os.path.join(self.run_dir, ACC_FILE.format(step))
        if os.path.exists(path):
            with np.load(path) as z:
                return _acc_from(z)
        if os.path.exists(resume_path(self.path)):
            with np.load(resume_path(self.path)) as z:
                if int(z["step"]) == step and "stats_df_count" in z.files:
                    return _acc_from(z)
        raise ValueError(f"{self.path}: no statistics accumulator at step {step} (in {self.run_dir} or the "
                         "restart state); the run cannot go on without frame files")

    def _accumulate(self, frame, phi_frame) -> None:
        if self.series["timesteps"][-1] >= self.stats_from:
            df = np.asarray(frame, np.float32).reshape(self.static["df_shape"])
            axes = tuple(int(a) for a in self.static["df_stats_agg_axes"])
            count = float(np.prod([df.shape[a] for a in axes]))
            self.acc["df"].merge(*(np.asarray(f(df, axis=axes, keepdims=True), np.float64) for f in (np.mean, np.var, np.min, np.max)), count)
            self.acc["phi"].push(phi_frame)
        steps = self.series["solver_steps"]
        _save_npz(os.path.join(self.run_dir, ACC_FILE.format(steps[-1])), _acc_state(self.acc))
        # keep the accumulators of the snapshots and of the last two frames
        recent = {int(s) for s in steps[-2:]}
        for name in os.listdir(self.run_dir):
            m = re.fullmatch(r"dataset_stats_(\d+)\.npz", name)
            if m and int(m.group(1)) not in recent and not os.path.exists(os.path.join(self.run_dir, f"step_{m.group(1)}.npz")):
                os.remove(os.path.join(self.run_dir, name))

    @property
    def n_frames(self) -> int:
        return len(self.series["timesteps"])

    def add(self, df, phi, fluxes, state, ky_spec, kx_spec, integrals: Optional[Callable] = None,
            flux_spec=None) -> None:
        """Write one frame.

        ``integrals`` (spectral df -> (phi, fluxes)) enables the df quantization loss. ``flux_spec`` is
        the heat flux per species and ky (nan without it).
        """
        idx = self.n_frames
        if self.frames:
            for sub in ("f", "phi"):
                os.makedirs(os.path.join(self.path, "fields", sub), exist_ok=True)
        if self.bits == "f32":
            frame = df_to_real(df)
            if self.frames:
                _atomic_write(frame_path(self.path, "timestep", idx, "f32"), np.asarray(frame, np.float32).tobytes())
        else:
            frame = df_frame(df)
            if self.frames:
                _write_frame(frame_path(self.path, "timestep", idx, self.bits), np.asarray(frame).view(np.uint16).ravel(), self.bits)
        phi_frame = phi_to_reim(phi)
        if self.frames:
            _atomic_write(poten_path(self.path, idx), phi_frame.tobytes())
        loss = quantization_loss(df, frame, integrals)
        flux = np.asarray(fluxes, np.float64).reshape(self.static["n_species"], len(FLUX_LABELS))
        err = np.asarray(loss["quant_flux_err"], np.float64)
        loss["quant_flux_err"] = np.broadcast_to(err.reshape(flux.shape) if err.size > 1 else err, flux.shape).copy()
        for k, v in loss.items():
            self.series[k].append(v)
        self.series["timesteps"].append(float(np.ravel(np.asarray(state.time))[0]))
        self.series["solver_steps"].append(int(np.ravel(np.asarray(state.step))[0]))
        self.series["flux"].append(flux)
        self.series["kyspec"].append(np.asarray(ky_spec, np.float64))
        self.series["kxspec"].append(np.asarray(kx_spec, np.float64))
        nky = np.shape(ky_spec)[-1]
        spec = np.full((flux.shape[0], nky), np.nan) if flux_spec is None else np.asarray(flux_spec, np.float64)
        self.series["fluxspec"].append(spec.reshape(flux.shape[0], nky))
        self.series["growth"].append(np.asarray(state.last_growth_rate, np.float64))
        if not self.frames:
            self._accumulate(np.asarray(frame, np.float32), phi_frame)
        write_run(self.path, self.metadata(), self.first_config, self.pruned)

    def metadata(self) -> dict:
        meta = {**self.carried, **self.static}
        for k, v in self.series.items():
            meta[k] = np.asarray(v)
        n = self.n_frames
        if not self.frames:
            meta["frames_dropped_count"] = n
        if "phi_source_frames" in self.carried:
            src = list(np.asarray(self.carried["phi_source_frames"]).astype(str))
            src += [str(self.static.get("phi_source", "solver_exact"))] * (n - len(src))
            meta["phi_source_frames"] = np.array(src)
            meta["phi_source"] = src[0] if len(set(src)) == 1 else "mixed"
        if "thinned_from" in self.carried:
            base = np.asarray(self.carried["thinned_from"], np.int64)
            start = base[-1] + 1 if len(base) else 0
            meta["thinned_from"] = np.concatenate([base, np.arange(start, start + n - len(base))])
        return meta

    def write_resume(self, df, state, dump_origin: Optional[float] = None) -> None:
        """Replace ``restart/`` with ``df`` and ``state``, the state of the last frame written."""
        if not self.n_frames:
            return
        folder = os.path.join(self.path, RESUME_DIR)
        os.makedirs(folder, exist_ok=True)
        arrays = {
            "df": np.asarray(df).astype(RESUME_DTYPES[self.resume_dtype]),
            **{k: np.asarray(getattr(state, k)) for k in STATE_FIELDS},
            "frame": np.array(self.n_frames - 1),
        }
        if dump_origin is not None:
            arrays["dump_origin"] = np.array(dump_origin, np.float64)
        if not self.frames:
            arrays.update(_acc_state(self.acc))
        with open(self.config_path, "rb") as fh:
            _atomic_write(os.path.join(folder, "config.yaml"), fh.read())
        _save_npz(resume_path(self.path), arrays)
        write_metadata(self.path, load_metadata(self.path))

    def finalize(self) -> None:
        if self.n_frames and self.series["timesteps"][-1] >= self.stats_from:
            if self.frames:
                write_statistics(self.path, self.stats_from)
            else:
                write_run(self.path, {**self.metadata(), **_acc_moments(self.acc)}, self.first_config, self.pruned)
        if self.n_frames:
            print(f"  dataset {os.path.basename(self.path)}: {quantization_summary(self.metadata())}")


def mark_final(traj: str, stopped: str, message: str = "", drop_frames: bool = False) -> dict:
    """Mark a trajectory that ends early by design (e.g. ``decayed``) as final: ``outcome.final``.

    A run stopped before its end has no statistics yet: they are computed here, from the stored frames
    and the ``dataset.stats_from`` of its last leg's config (none when no frame is at or after it), or from the
    accumulator of its restart state.
    With ``drop_frames`` the frame files are deleted after the statistics, as for stable runs; the per-frame
    values stay in ``diagnostics.npz`` and the flags ``frames_dropped`` and ``frames_dropped_count`` are set.

    Args:
        traj: Run folder.
        stopped: Why the run ends where it does, e.g. ``decayed``.
        message: Free text, e.g. what the decision rests on.
        drop_frames: Delete the frame files.

    Returns:
        The metadata written.
    """
    meta = load_metadata(traj)
    if meta is None or not len(meta.get("timesteps", ())):
        raise FileNotFoundError(f"{traj}: no frames to mark")
    times = np.asarray(meta["timesteps"])
    if "frames_dropped" in meta:
        with np.load(resume_path(traj)) as z:
            if int(z["step"]) != int(np.asarray(meta["solver_steps"])[-1]) or "stats_df_count" not in z.files:
                raise ValueError(f"{traj}: the restart state is not at the last frame; resume the run first")
            meta.update(_acc_moments(_acc_from(z)))
    else:
        section = (_read_config(os.path.join(traj, RESUME_DIR, "config.yaml")) or {}).get("dataset") or {}
        stats_from = float(section.get("stats_from") or 0.0)
        if times[-1] >= stats_from:
            meta = write_statistics(traj, stats_from)
    old = meta.get("outcome") if isinstance(meta.get("outcome"), dict) else {}
    meta["outcome"] = {**old, "final": True, "stopped": str(stopped), "message": str(message),
                       "frames": int(len(times)), "t": float(times[-1]),
                       "date": datetime.date.today().isoformat()}
    if not drop_frames or "frames_dropped" in meta:
        return write_metadata(traj, meta)
    meta["frames_dropped"] = datetime.date.today().isoformat()
    meta["frames_dropped_count"] = int(len(times))
    write_metadata(traj, meta)
    shutil.rmtree(os.path.join(traj, "fields"), ignore_errors=True)
    return write_metadata(traj, meta)


def cut_head(traj: str, t_cut: float) -> dict:
    """Move the frames before time ``t_cut`` to the removed frames (``removed.*``, ``manifest.removed_frames``).

    The kept frames are renumbered from 0, ``thinned_from`` holds their index before the cut,
    ``clipped_t_start`` the time of the first kept frame, the restart state its frame index after the cut,
    and the statistics are recomputed over the kept frames. One cut per trajectory, after its run reached
    the end of its last leg's config.

    Args:
        traj: Run folder with frame files.
        t_cut: First time kept.

    Returns:
        The metadata written.
    """
    meta, pruned, config = read_run(traj)
    if pruned is not None:
        raise FileExistsError(f"{traj}: the trajectory was cut before")
    if "frames_dropped" in meta:
        raise ValueError(f"{traj} keeps no frame files; its full history stays in the metadata")
    times = np.asarray(meta["timesteps"])
    n = len(times)
    k = int(np.searchsorted(times, t_cut, side="left"))
    if k == 0:
        return meta
    if k >= n:
        raise ValueError(f"{traj}: no frame at or after t = {t_cut} (last t = {times[-1]:.3f})")
    last = _read_config(os.path.join(traj, RESUME_DIR, "config.yaml"))
    if last is None or not _config_ended(last, times[-1], np.asarray(meta["solver_steps"])[-1]):
        raise ValueError(f"{traj}: its run has not reached the end of its config; cut it after the run ends")
    ext = meta.get("extension_start")
    if ext is not None and int(ext) <= k:
        raise ValueError(f"{traj}: the cut removes every frame before extension_start {ext}")
    per_frame = [key for key in (*SERIES_KEYS, *CARRIED_PER_FRAME) if key in meta and len(np.atleast_1d(meta[key])) == n]
    index = np.asarray(meta["thinned_from"], np.int64) if "thinned_from" in meta else np.arange(n)
    pruned = {"dropped_index": index[:k], **{key: np.asarray(meta[key])[:k] for key in per_frame}}
    for key in per_frame:
        meta[key] = np.asarray(meta[key])[k:]
    meta["thinned_from"] = index[k:]
    meta["clipped_t_start"] = float(times[k])
    if ext is not None:
        meta["extension_start"] = int(ext) - k
    if meta.get("first_frame") is not None:
        meta["first_frame"] = max(int(meta["first_frame"]) - k, 0)
    bits = frame_bits(traj)
    for kind in ("timestep", "poten"):
        for i in range(n):
            path = frame_path(traj, kind, i, bits)
            if i < k:
                os.remove(path)
            else:
                os.replace(path, frame_path(traj, kind, i - k, bits))
    with np.load(resume_path(traj)) as z:
        state = {key: z[key] for key in z.files}
    state["frame"] = np.array(int(state["frame"]) - k)
    _save_npz(resume_path(traj), state)
    write_run(traj, meta, config, pruned)
    return write_statistics(traj, float(times[k]))


def linear_metadata(frames, source: str, t: float) -> dict:
    """``linear`` metadata of the linear frames written by :func:`write_linear_frames`."""
    df, phi = frames
    return {
        "linear_bin": f"linear/{LINEAR_FILES[0]}",
        "linear_poten_bin": f"linear/{LINEAR_FILES[1]}",
        "linear_shape": tuple(int(s) for s in df.shape),
        "linear_poten_shape": tuple(int(s) for s in phi.shape),
        "linear_layout": "(re/im, species, vpar, mu, s, kx, ky), spectral",
        "linear_poten_layout": "(re/im, s, kx, ky), spectral",
        "linear_space": "spectral",
        "linear_code": "gyaradax",
        "linear_source": str(source),
        "linear_t": float(t),
    }


def linear_frames(df, phi) -> tuple[np.ndarray, np.ndarray]:
    """float32 spectral frames of a linear eigenmode: df ``(re/im, species, ...)`` and phi ``(re/im, s, kx, ky)``."""
    df = np.asarray(df)
    if df.ndim == 5:
        df = df[None]
    phi = np.asarray(phi)
    return np.stack([df.real, df.imag]).astype(np.float32), np.stack([phi.real, phi.imag]).astype(np.float32)


def write_linear_frames(data_dir: str, frames, keep_existing: bool = False) -> None:
    """Write :func:`linear_frames` as raw ``LINEAR_FILES``; ``keep_existing`` keeps sized files."""
    os.makedirs(data_dir, exist_ok=True)
    for name, arr in zip(LINEAR_FILES, frames):
        path = os.path.join(data_dir, name)
        if keep_existing and os.path.isfile(path) and os.path.getsize(path) == arr.nbytes:
            continue
        _atomic_write(path, np.ascontiguousarray(arr).tobytes())


def attach_linear(traj: str, frames, source: str, t: float) -> None:
    """Write the linear eigenmode ``frames`` into ``linear/`` of a run folder and its ``linear`` metadata."""
    meta = load_metadata(traj)
    if meta is None:
        raise FileNotFoundError(f"{traj} is not a run folder yet; attach the linear solve after the nonlinear run")
    write_linear_frames(os.path.join(traj, "linear"), frames)
    write_metadata(traj, {**meta, **linear_metadata(frames, source, t)})


def save_linear(output_dir: str, frames, t: float) -> None:
    """Keep a linear eigenmode in ``eigenmode/`` of a linear run's output folder, for :func:`attach_saved_linear`."""
    folder = os.path.join(output_dir, LINEAR_SAVED)
    write_linear_frames(folder, frames)
    info = {"t": float(t), "shapes": [[int(n) for n in a.shape] for a in frames]}
    _atomic_write(os.path.join(folder, "eigenmode.json"), json.dumps(info).encode())


def attach_saved_linear(traj: str, output_dir: str) -> None:
    """Attach the eigenmode kept by :func:`save_linear` to a run folder, as a linear run with a dataset does."""
    folder = os.path.join(output_dir, LINEAR_SAVED)
    with open(os.path.join(folder, "eigenmode.json")) as fh:
        info = json.load(fh)
    frames = tuple(np.fromfile(os.path.join(folder, name), np.float32).reshape(shape)
                   for name, shape in zip(LINEAR_FILES, info["shapes"]))
    attach_linear(traj, frames, os.path.abspath(output_dir), info["t"])


def quantization_summary(meta: dict) -> str:
    """Median bf16 loss over the frames of a trajectory's metadata."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = {k: np.nanmedian(np.abs(np.asarray(meta[k], np.float64)), axis=0)
               for k in ("quant_phi_df_err", "quant_flux_err")}
    heat = np.reshape(med["quant_flux_err"], (len(meta["species"]), -1))[:, FLUX_LABELS.index("eflux")]
    eflux = ", ".join(f"eflux {name} {err:.1e}" for name, err in zip(meta["species"], heat))
    return f"bf16 loss (median relative error): phi from df {med['quant_phi_df_err']:.1e}, {eflux}"


def write_statistics(traj: str, stats_from: float = 0.0) -> dict:
    """df / phi moments of the stored frames from time ``stats_from`` on, written into the metadata."""
    meta = load_metadata(traj)
    if meta is None:
        raise FileNotFoundError(f"{traj} is not a run folder")
    if "frames_dropped" in meta:
        raise ValueError(f"{traj} keeps no frame files; its statistics were accumulated while it ran")
    times = np.asarray(meta["timesteps"])
    first = int(np.searchsorted(times, stats_from, side="left"))
    if first >= len(times):
        raise ValueError(f"{traj}: no frame at or after t = {stats_from} (last t = {times[-1]:.3f})")
    bits = frame_bits(traj)
    axes = tuple(int(a) for a in meta["df_stats_agg_axes"])
    df_stats, phi_stats = RunningStats(), RunningStats()
    phi_shape = (2, *meta["phi_shape"])
    for i in range(first, len(times)):
        df = read_frame(frame_path(traj, "timestep", i, bits), meta["df_shape"])
        count = float(np.prod([df.shape[a] for a in axes]))
        df_stats.merge(
            *(np.asarray(f(df, axis=axes, keepdims=True), np.float64) for f in (np.mean, np.var, np.min, np.max)),
            count,
        )
        phi_stats.push(np.fromfile(poten_path(traj, i), np.float32).reshape(phi_shape))
    stats = {**df_stats.moments("df"), **phi_stats.moments("phi")}
    return write_metadata(traj, {**{k: v for k, v in meta.items() if k not in stats}, **stats})
