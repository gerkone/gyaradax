"""Preprocessed dataset output: quantized real-space frames and metadata in the neugk kvikio layout.

A trajectory lives in ``<root>/<name>_ifft_realpotens/``::

    data/timestep_NNNNN.<bits>.bin   df in real space, (re/im, species, vpar, mu, s, x, y);
                                     adiabatic runs have no species axis
    data/poten_NNNNN.bin             phi in real space, (re/im, x, s, y), every ky mode, raw float32
                                     (metadata ``phi_layout`` ``reim``)
    metadata.pkl                     everything below, including the statistics, as the metadata tree
                                     of :mod:`gyaradax.io.schema` (readers get the flat keys)
    metadata_light.pkl               the same without the per-element df / phi moments
    config.yaml                      the run's effective config
    .gyaradax_run                    the run directory that writes the trajectory
    resume/state.npz                 df (complex64, or complex128) and solver state of the last frame
    resume/config.yaml               the config of the leg that wrote it
    data/linear.bin                  from a linear run of the config: the final df (the eigenmode) in
                                     spectral space, (re/im, species, vpar, mu, s, kx, ky), float32
    data/linear_poten.bin            its phi, (re/im, s, kx, ky), float32

``bits`` (df frames) is ``zstd16`` (bfloat16 values byte-shuffled and zstd-compressed in 4 MiB chunks behind
a 4 KiB header, ``neugk_jax.dataset.zframe`` v1), ``bf16`` (the raw values) or ``f32`` (unrounded float32,
``timestep_NNNNN.bin`` as in the stored adiabatic set); the metadata records the precision as ``quantization``. Keys, transforms and
rounding follow ``neugk_jax.dataset.preprocess.preprocess_gyaradax_kinetic``, so the neugk
loaders read the output unchanged. The df / phi statistics are computed from the stored frames
once the run ends (:func:`write_statistics`). Every leg of the run replaces the resume dump at
its end, so ``gyaradax run TRAJECTORY`` can extend the trajectory without the run directory.

The folder follows the unified data schema of neugk-jax (``docs/datagen_spec.md`` there), so
``scripts/add_runs_to_unified.py`` converts it unchanged. ``config.yaml`` is the config of the leg
that wrote frame 0; a leg that continues past the end of that config sets ``extension_start``.
Every metadata key has a place in :data:`gyaradax.io.schema.TREE_PATHS`.

With ``frames=False`` (``--dataset-frames none``) no frame files are written: the per-frame metadata, the
resume dump and the statistics are, the statistics accumulated frame by frame from the same rounded
values and kept between legs in ``stats_acc.npz``; the metadata flags ``frames_dropped`` (the date)
and ``frames_dropped_count`` (the number of frames). :func:`cut_head` drops the first frames of a
trajectory into ``metadata_pruned_frames.pkl``; :func:`mark_final` marks a trajectory that ends early
by design (``outcome.final``).
"""

from __future__ import annotations

import datetime
import glob
import os
import pickle
import re
import shutil
import struct
import warnings
from typing import Any, Callable, Optional

import numpy as np
import yaml

from gyaradax.io.schema import FLUX_LABELS, LIGHT_DROP_KEYS, TREE_PATHS, flatten_metadata, nest_metadata

# geometry entries of the kinetic dataset (neugk_jax.dataset.preprocess.kinetic_geometry)
GEOMETRY_KEYS = ("kxrh", "krho", "intvp", "vpgr", "intmu", "mugr", "ints", "bn", "bt_frac", "rfun", "efun",
                 "little_g", "mas", "tmp", "de", "signz", "vthrat", "d2X", "signB", "parseval")

OWNER_FILE = ".gyaradax_run"
RESUME_DIR = "resume"
STATE_FIELDS = ("time", "step", "accumulated_norm_factor", "window_start_amp", "last_growth_rate")
RESUME_DTYPES = {"f32": np.complex64, "f64": np.complex128}

# zstd16 shard layout (neugk_jax.dataset.zframe v1)
MAGIC, VERSION, ALIGN, CHUNK_BYTES = b"NGKZ", 1, 4096, 4 << 20
_FIXED = struct.Struct("<4sIIQQQ")


def trajectory_path(root: str, name: str) -> str:
    return os.path.join(root, f"{name}_ifft_realpotens")


def _claim(traj: str, run_dir: str, takeover: bool = False) -> None:
    """Make ``traj`` the trajectory of ``run_dir``, refusing one another run or tool wrote.

    ``takeover`` hands a gyaradax trajectory to ``run_dir``: a run extending it from its resume dump.
    """
    owner_path = os.path.join(traj, OWNER_FILE)
    if os.path.islink(traj):
        raise FileExistsError(f"{traj} is a symlink to an existing trajectory; choose another dataset name")
    owner = open(owner_path).read().strip() if os.path.exists(owner_path) else None
    if owner is None and os.path.isdir(traj) and os.listdir(traj):
        raise FileExistsError(f"{traj} exists and was not written by a gyaradax run; choose another dataset name")
    if owner is not None and owner != run_dir and not takeover:
        raise FileExistsError(f"{traj} belongs to the run in {owner}; choose another dataset name")
    os.makedirs(os.path.join(traj, "data"), exist_ok=True)
    if owner != run_dir:
        _atomic_write(owner_path, (run_dir + "\n").encode())


def resume_path(traj: str) -> str:
    return os.path.join(traj, RESUME_DIR, "state.npz")


def is_trajectory(path: str) -> bool:
    return os.path.isdir(path) and os.path.exists(os.path.join(path, OWNER_FILE))


def frame_bits(traj: str) -> str:
    names = os.listdir(os.path.join(traj, "data")) if os.path.isdir(os.path.join(traj, "data")) else []
    if any(re.fullmatch(r"timestep_\d{5}\.bin", n) for n in names):
        return "f32"
    return "bf16" if names and not any(n.endswith(".zstd16.bin") for n in names) else "zstd16"


def frame_path(traj: str, kind: str, index: int, bits: str) -> str:
    suffix = "bin" if bits == "f32" else f"{bits}.bin"
    return os.path.join(traj, "data", f"{kind}_{int(index):05d}.{suffix}")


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


def phi_layout(meta: dict) -> str:
    return meta.get("phi_layout", "real")


def poten_path(traj: str, index: int) -> str:
    return os.path.join(traj, "data", f"poten_{int(index):05d}.bin")


def stored_frame(traj: str, kind: str, index: int) -> str:
    """Path of the stored ``zstd16``, ``bf16`` or ``f32`` frame ``index`` of ``kind``."""
    for bits in ("zstd16", "bf16", "f32"):
        path = frame_path(traj, kind, index, bits)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(frame_path(traj, kind, index, "bf16"))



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


def load_metadata(traj: str) -> Optional[dict]:
    for name in ("metadata.pkl", "metadata_light.pkl"):
        path = os.path.join(traj, name)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                return flatten_metadata(pickle.load(fh))
    return None


def write_metadata(traj: str, metadata: dict) -> None:
    """Write ``metadata.pkl`` and ``metadata_light.pkl``; a key without a place in the schema is refused."""
    unplaced = sorted(set(metadata) - set(TREE_PATHS))
    if unplaced:
        raise KeyError(f"{traj}: metadata keys without a place in the schema: {unplaced}")
    _atomic_write(os.path.join(traj, "metadata.pkl"), pickle.dumps(nest_metadata(metadata)))
    light = {k: v for k, v in metadata.items() if k not in LIGHT_DROP_KEYS}
    _atomic_write(os.path.join(traj, "metadata_light.pkl"), pickle.dumps(nest_metadata(light)))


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
    geom["nlapar"] = np.array(0.0)
    geom["nlbpar"] = np.array(0.0)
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
               "quant_phi_df_err", "quant_flux_err")


class DatasetWriter:
    """Appends one quantized frame per call to a trajectory of the preprocessed layout.

    ``start_step`` is the solver step the run starts from: frames of a previous leg past that
    step (a resume from an older snapshot) are dropped, earlier ones are kept and the new
    frames continue their numbering. ``finalize`` computes the statistics of the frames from
    time ``stats_from`` on. The trajectory belongs to the run directory holding ``config_path``:
    an existing trajectory of another run, or one not written by a run, is refused unless
    ``takeover`` (the run extends it from its resume dump). ``write_resume`` replaces the
    resume dump, with df in ``resume_dtype`` (f32 or f64). ``frames=False`` writes no frame files
    and accumulates the statistics while the run goes.
    """

    def __init__(self, root: str, name: str, geometry: dict, params: Any, config_path: str,
                 bits: str = "zstd16", start_step: int = 0, stats_from: float = 0.0,
                 resume_dtype: str = "f32", takeover: bool = False, frames: bool = True):
        if bits not in ("zstd16", "bf16", "f32"):
            raise ValueError(f"dataset bits must be zstd16, bf16 or f32, got {bits!r}")
        if resume_dtype not in RESUME_DTYPES:
            raise ValueError(f"resume dtype must be one of {sorted(RESUME_DTYPES)}, got {resume_dtype!r}")
        self.path = trajectory_path(root, name)
        self.bits = bits
        self.stats_from = float(stats_from)
        self.resume_dtype = resume_dtype
        self.config_path = config_path
        self.frames = bool(frames)
        _claim(self.path, os.path.dirname(os.path.abspath(config_path)), takeover=takeover)
        traj_config = os.path.join(self.path, "config.yaml")
        self.static = _static_metadata(geometry, params, traj_config)
        self.static["quantization"] = "f32" if bits == "f32" else "bf16"
        self.static.update(phi_layout=PHI_LAYOUT, phi_source="solver_exact")
        self.series: dict[str, list] = {k: [] for k in SERIES_KEYS}
        old = load_metadata(self.path)
        if old is not None and "species" not in old:
            raise ValueError(f"{self.path}: metadata predates the schema, migrate it first (neugk-jax scripts/migrate_metadata.py)")
        if old is not None and phi_layout(old) != PHI_LAYOUT:
            raise ValueError(f"{self.path}: legacy real poten frames (phi_layout {phi_layout(old)}), migrate them first")
        # an extended trajectory keeps every key of its metadata; the per-frame ones go on per new frame
        self.carried: dict[str, Any] = {}
        keep = 0
        if old is not None and len(old.get("timesteps", ())):
            keep = int(np.sum(np.asarray(old["solver_steps"]) <= start_step))
            if keep and ("frames_dropped" in old) == self.frames:
                stored = "no frame files" if self.frames else "frame files"
                raise ValueError(f"{self.path} has {stored}; continue it with --dataset-frames {'all' if not self.frames else 'none'}")
            for k in self.series:
                self.series[k] = list(np.asarray(old[k])[:keep])
            n_old = len(old["timesteps"])
            for k, v in old.items():
                if k in self.series or k in self.static or k == "frames_dropped_count":
                    continue
                if k in CARRIED_PER_FRAME and len(np.atleast_1d(v)) == n_old:
                    v = np.asarray(v)[:keep]
                self.carried[k] = v
            if "phi_source" in old and "phi_source_frames" not in old:
                self.carried["phi_source_frames"] = np.array([str(old["phi_source"])] * keep)
            for kind in ("timestep", "poten"):
                for path in glob.glob(os.path.join(self.path, "data", f"{kind}_*.bin")):
                    if int(re.search(rf"{kind}_(\d+)", path).group(1)) >= keep:
                        os.remove(path)
        if not self.frames:
            self.static["frames_dropped"] = str((old or {}).get("frames_dropped") or datetime.date.today().isoformat())
        ext = self.carried.get("extension_start")
        if ext is None or int(ext) >= keep:
            self.carried.pop("extension_start", None)
            first = _read_config(traj_config) if keep else None
            if first is not None and _config_ended(first, self.series["timesteps"][-1], self.series["solver_steps"][-1]):
                self.carried["extension_start"] = keep
        outcome = self.carried.get("outcome")
        if isinstance(outcome, dict) and outcome.get("final"):
            # a new leg continues a trajectory marked final: it is no longer
            self.carried["outcome"] = {**outcome, "final": False}
        if not keep or not os.path.exists(traj_config):
            shutil.copyfile(config_path, traj_config)
        self.acc = {k: RunningStats() for k in ("df", "phi")}
        self.acc_complete = True
        if not self.frames:
            self._load_acc()

    def _acc_path(self) -> str:
        return os.path.join(self.path, "stats_acc.npz")

    def _load_acc(self) -> None:
        n = self.n_frames
        if n == 0:
            return
        try:
            with np.load(self._acc_path()) as z:
                if int(z["n_frames"]) == n:
                    self.acc = {k: RunningStats.from_state(z, k) for k in self.acc}
                    return
        except FileNotFoundError:
            pass
        # the accumulator does not match the frames kept (resume from an older snapshot)
        self.acc_complete = False

    def _accumulate(self, frame, phi_frame) -> None:
        if self.series["timesteps"][-1] >= self.stats_from:
            df = np.asarray(frame, np.float32).reshape(self.static["df_shape"])
            axes = tuple(int(a) for a in self.static["df_stats_agg_axes"])
            count = float(np.prod([df.shape[a] for a in axes]))
            self.acc["df"].merge(*(np.asarray(f(df, axis=axes, keepdims=True), np.float64) for f in (np.mean, np.var, np.min, np.max)), count)
            self.acc["phi"].push(phi_frame)
        arrays = {"n_frames": np.array(self.n_frames)}
        for k, r in self.acc.items():
            arrays.update(r.state(k))
        tmp = f"{self._acc_path()}.tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, self._acc_path())

    @property
    def n_frames(self) -> int:
        return len(self.series["timesteps"])

    def add(self, df, phi, fluxes, state, ky_spec, kx_spec, integrals: Optional[Callable] = None) -> None:
        """Write one frame; ``integrals`` (spectral df -> (phi, fluxes)) enables the df quantization loss."""
        idx = self.n_frames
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
        self.series["growth"].append(np.asarray(state.last_growth_rate, np.float64))
        if not self.frames:
            self._accumulate(np.asarray(frame, np.float32), phi_frame)
        write_metadata(self.path, self.metadata())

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
        """Replace ``resume/`` with ``df`` and ``state``, the state of the last frame written."""
        folder = os.path.join(self.path, RESUME_DIR)
        os.makedirs(folder, exist_ok=True)
        arrays = {
            "df": np.asarray(df).astype(RESUME_DTYPES[self.resume_dtype]),
            **{k: np.asarray(getattr(state, k)) for k in STATE_FIELDS},
            "frame": np.array(self.n_frames - 1),
        }
        if dump_origin is not None:
            arrays["dump_origin"] = np.array(dump_origin, np.float64)
        with open(self.config_path, "rb") as fh:
            _atomic_write(os.path.join(folder, "config.yaml"), fh.read())
        # the state file goes last: it is the commit point of the dump
        tmp = f"{resume_path(self.path)}.tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, resume_path(self.path))

    def finalize(self) -> None:
        if self.n_frames and self.series["timesteps"][-1] >= self.stats_from:
            if self.frames:
                write_statistics(self.path, self.stats_from)
            elif self.acc_complete:
                stats = {**self.acc["df"].moments("df"), **self.acc["phi"].moments("phi")}
                meta = load_metadata(self.path)
                write_metadata(self.path, {**{k: v for k, v in meta.items() if k not in stats}, **stats})
            else:
                print(f"  dataset {os.path.basename(self.path)}: no statistics (stats_acc.npz does not match the frames kept)")
        if self.n_frames:
            print(f"  dataset {os.path.basename(self.path)}: {quantization_summary(self.metadata())}")


# per-frame keys outside the series that an extension carries on
CARRIED_PER_FRAME = ("phi_source_frames", "thinned_from")
PRUNED_FILE = "metadata_pruned_frames.pkl"
LINEAR_FILES = ("linear.bin", "linear_poten.bin")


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


def _accumulated_statistics(traj: str, n_frames: int) -> dict:
    """df / phi moments of a trajectory without frame files, from its ``stats_acc.npz``."""
    path = os.path.join(traj, "stats_acc.npz")
    with np.load(path) as z:
        if int(z["n_frames"]) != n_frames:
            raise ValueError(f"{path} holds {int(z['n_frames'])} frames, the metadata {n_frames}")
        return {**RunningStats.from_state(z, "df").moments("df"), **RunningStats.from_state(z, "phi").moments("phi")}


def mark_final(traj: str, stopped: str, message: str = "") -> dict:
    """Mark a trajectory that ends early by design (e.g. ``decayed``) as final: ``outcome.final``.

    A run stopped before its end has no statistics yet: they are computed here, from the
    ``dataset.stats_from`` of its last leg's config.

    Args:
        traj: Trajectory directory.
        stopped: Why the run ends where it does, e.g. ``decayed``.
        message: Free text, e.g. what the decision rests on.

    Returns:
        The metadata written.
    """
    meta = load_metadata(traj)
    if meta is None or not len(meta.get("timesteps", ())):
        raise FileNotFoundError(f"{traj}: no frames to mark")
    times = np.asarray(meta["timesteps"])
    section = (_read_config(os.path.join(traj, RESUME_DIR, "config.yaml")) or {}).get("dataset") or {}
    stats_from = float(section.get("stats_from") or 0.0)
    if "frames_dropped" in meta:
        meta.update(_accumulated_statistics(traj, len(times)))
    else:
        meta = write_statistics(traj, stats_from)
    old = meta.get("outcome") if isinstance(meta.get("outcome"), dict) else {}
    meta["outcome"] = {**old, "final": True, "stopped": str(stopped), "message": str(message),
                       "frames": int(len(times)), "t": float(times[-1]),
                       "date": datetime.date.today().isoformat()}
    write_metadata(traj, meta)
    return meta


def cut_head(traj: str, t_cut: float) -> dict:
    """Drop the frames before time ``t_cut``; their per-frame values go to ``metadata_pruned_frames.pkl``.

    The kept frames are renumbered from 0, ``thinned_from`` holds their index before the cut,
    ``clipped_t_start`` the time of the first kept frame, and the statistics are recomputed over
    the kept frames. The resume dump keeps its frame index (the index before the cut). One cut per
    trajectory, after its run reached the end of its last leg's config; the trajectory is then marked
    final (``outcome.final``, ``stopped`` None), since it holds fewer frames than its config asks for.

    Args:
        traj: Trajectory directory with frame files.
        t_cut: First time kept.

    Returns:
        The metadata written.
    """
    meta = load_metadata(traj)
    if meta is None:
        raise FileNotFoundError(f"no metadata in {traj}")
    pruned_path = os.path.join(traj, PRUNED_FILE)
    if os.path.exists(pruned_path):
        raise FileExistsError(f"{pruned_path} exists: the trajectory was cut before")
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
    pruned = {"dropped_index": np.arange(k), **{key: np.asarray(meta[key])[:k] for key in per_frame}}
    _atomic_write(pruned_path, pickle.dumps(pruned))
    index = np.asarray(meta["thinned_from"], np.int64) if "thinned_from" in meta else np.arange(n)
    for key in per_frame:
        meta[key] = np.asarray(meta[key])[k:]
    meta["thinned_from"] = index[k:]
    meta["clipped_t_start"] = float(times[k])
    if ext is not None:
        meta["extension_start"] = int(ext) - k
    if meta.get("first_frame") is not None:
        meta["first_frame"] = max(int(meta["first_frame"]) - k, 0)
    data = os.path.join(traj, "data")
    for kind in ("timestep", "poten"):
        files = {int(m.group(1)): os.path.join(data, f) for f in os.listdir(data)
                 if (m := re.fullmatch(rf"{kind}_(\d{{5}})\.(?:[a-z0-9]+\.)?bin", f))}
        for i in range(k):
            if i in files:
                os.remove(files[i])
        for i in range(k, n):
            if i in files:
                os.replace(files[i], files[i].replace(f"{kind}_{i:05d}.", f"{kind}_{i - k:05d}."))
    old = meta.get("outcome") if isinstance(meta.get("outcome"), dict) else {}
    meta["outcome"] = {**old, "final": True, "stopped": None, "message": f"frames before t {float(times[k]):g} cut",
                       "frames": int(n - k), "t": float(times[-1]), "date": datetime.date.today().isoformat()}
    write_metadata(traj, meta)
    return write_statistics(traj, float(times[k]))


def linear_metadata(frames, source: str, t: float) -> dict:
    """``linear`` metadata of the linear frames written by :func:`write_linear_frames`."""
    df, phi = frames
    return {
        "linear_bin": f"data/{LINEAR_FILES[0]}",
        "linear_poten_bin": f"data/{LINEAR_FILES[1]}",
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
        raise FileNotFoundError(f"no metadata in {traj}")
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
    meta = {**{k: v for k, v in meta.items() if k not in stats}, **stats}
    write_metadata(traj, meta)
    return meta
