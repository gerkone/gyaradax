"""GKW I/O: dump readers, input.dat / geom.dat parsing, GKW run directory -> YAML."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from typing import Any, Dict, Tuple

import jax.numpy as jnp
import numpy as np

_NUMBER = r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?"

ParsedInput = Mapping[str, Mapping[str, Any]]

_TRUE_STRINGS = (".true.", "true", "t")
_FALSE_STRINGS = (".false.", "false", "f")


def as_float(value: Any, default: float) -> float:
    """Coerce a parsed namelist scalar to float, preserving default-on-None."""
    return float(default) if value is None else float(value)


def as_int(value: Any, default: int) -> int:
    """Coerce a parsed namelist scalar to int, preserving default-on-None."""
    return int(default) if value is None else int(value)


def as_bool(value: Any, default: bool) -> bool:
    """Coerce a parsed namelist value to bool, as GKW reads it.

    Args:
        value: Parsed value (bool, or a string such as ``.true.`` / ``T``).
        default: Returned for None or an unrecognised value.

    Returns:
        The boolean.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lv = value.strip().lower()
        if lv in _TRUE_STRINGS:
            return True
        if lv in _FALSE_STRINGS:
            return False
    return bool(default)


def species_blocks(parsed: ParsedInput) -> tuple[Mapping[str, Any], ...]:
    """Repeated species sections in file order, named species, species0, species00, ..."""
    return tuple(value for key, value in parsed.items() if re.fullmatch("species0*", key))


def dump_scalar(path, field, *, default=None) -> float:
    """Read a dump header field. Missing metadata is an error unless a default is supplied."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        if default is None:
            raise
        return default
    match = re.search(rf"\b{re.escape(field)}\s*=\s*([^\s,/]*)", text, re.I)
    if match:
        return float(match[1].replace("D", "E").replace("d", "e"))
    if default is None:
        raise ValueError(f"{field} not found in {path}")
    return default


def load_gkw_table(path, *, optional=False):
    """Read an ASCII diagnostic as (samples, columns), including Fortran ES13.5 overflow."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        if optional:
            return None
        raise
    if not text.strip():
        if optional:
            return None
        raise ValueError(f"Empty GKW table: {path}")
    # A three-digit exponent can displace the E, e.g. 1.14010+100.
    text = re.sub(r"(?<=[0-9.])([+-][0-9]{2,})(?=\s|$)", r"E\1", text)
    return np.loadtxt(StringIO(text), ndmin=2)


def grid_axis(path):
    """Read a GKW grid vector, collapsing repeated rows or columns of the grid."""
    data = load_gkw_table(path)
    if 1 in data.shape:
        return data.ravel()
    if Path(path).name in ("krho", "intmu.dat", "vperp.dat"):
        return data[:, 0]
    return data[0]


def load_gkw_dump(
    file_path: str, resolution: Tuple[int, ...], n_species: int = 1
) -> Tuple[jnp.ndarray, Dict[str, Any]]:
    """
    Load a GKW distribution function and associated metadata (.dat).

    Args:
        file_path: Path to the binary dump file.
        resolution: Grid shape (nvpar, nmu, ns, nkx, nky).
        n_species: Number of kinetic species stored in the dump.
            For adiabatic electrons (default), n_species=1.
            For kinetic electrons, n_species=2 (ions + electrons).

    Returns:
        (df, info_dict) where df has shape:
            (nvpar, nmu, ns, nkx, nky) when n_species=1
            (n_species, nvpar, nmu, ns, nkx, nky) when n_species>1
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"GKW dump not found: {file_path}")

    # 1. Load distribution function
    with open(file_path, "rb") as fid:
        ff = np.fromfile(fid, dtype=np.float64)
    nvpar, nmu, ns, nkx, nky = resolution

    if n_species == 1:
        knth = np.reshape(ff, (2, nvpar, nmu, ns, nkx, nky), order="F")
        df = jnp.array(knth[0] + 1j * knth[1], dtype=jnp.complex128)
    else:
        # GKW Fortran layout: species is the outermost (slowest) index;
        # (2_re_im, nvpar, nmu, ns, nkx, nky, nspecies) -> move species to leading axis.
        knth = np.reshape(ff, (2, nvpar, nmu, ns, nkx, nky, n_species), order="F")
        df_np = knth[0] + 1j * knth[1]
        df = jnp.array(np.moveaxis(df_np, -1, 0), dtype=jnp.complex128)

    return df, {"path": file_path, "time": dump_scalar(file_path + ".dat", "TIME", default=0.0)}


def K_files(directory):
    """Distribution dumps of a GKW run directory: ``K*`` files, then numbered files.

    Args:
        directory: GKW run directory.

    Returns:
        Sorted file names.
    """
    files = os.listdir(directory)
    digit_files = sorted([file for file in files if file.isdigit()], key=lambda x: int(x))
    k_files = sorted([file for file in files if file.startswith("K") and not file.endswith(".dat")])
    return k_files + digit_files


def poten_files(directory):
    """Potential dumps of a GKW run directory.

    Args:
        directory: GKW run directory.

    Returns:
        ``(names, indices)``: the sorted ``Poten*`` file names and their 0-based dump indices.
    """
    files = os.listdir(directory)
    poten_files = sorted([file for file in files if file.startswith("Poten")])
    timestep_slices = [int(f.replace("Poten", "")) for f in poten_files]
    return poten_files, np.array(timestep_slices) - 1


def _strip_inline_comment(line: str) -> str:
    """Strip Fortran '!' comments while respecting quoted strings."""
    out = []
    quote = None
    for ch in line:
        if quote is None and ch in ("'", '"'):
            quote = ch
            out.append(ch)
            continue
        if quote is not None and ch == quote:
            quote = None
            out.append(ch)
            continue
        if quote is None and ch == "!":
            break
        out.append(ch)
    return "".join(out).strip()


def _split_top_level_commas(text: str):
    """Split comma-separated assignments, ignoring commas inside quotes."""
    chunks = []
    buf = []
    quote = None
    for ch in text:
        if quote is None and ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if quote is not None and ch == quote:
            quote = None
            buf.append(ch)
            continue
        if quote is None and ch == ",":
            chunk = "".join(buf).strip()
            if chunk:
                chunks.append(chunk)
            buf = []
            continue
        buf.append(ch)
    chunk = "".join(buf).strip()
    if chunk:
        chunks.append(chunk)
    return chunks


def _parse_namelist_value(value: str):
    """Parse Fortran-namelist-like scalar values into Python scalars."""
    v = value.strip().rstrip(",")
    if not v:
        return ""

    if (v.startswith("'") and v.endswith("'")) or (v.startswith('"') and v.endswith('"')):
        return v[1:-1]

    lv = v.lower()
    if lv in _TRUE_STRINGS:
        return True
    if lv in _FALSE_STRINGS:
        return False

    # handle fortran double-exponent notation 1.0d+00
    num = v.replace("D", "e").replace("d", "e")
    if re.fullmatch(r"[+-]?\d+", num):
        try:
            return int(num)
        except ValueError:
            pass
    if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", num):
        try:
            return float(num)
        except ValueError:
            pass
    return v


def load_geom_dat_file(file_path: str) -> Dict[str, Any]:
    """Read a GKW ``geom.dat`` file.

    Args:
        file_path: Path to ``geom.dat``.

    Returns:
        Dict of the scalars and arrays it holds.
    """
    data: dict[str, Any] = {}
    with open(file_path, "r") as f:
        lines = f.readlines()

    key: str | None = None
    values: list[float] = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) == 1 and not re.fullmatch(_NUMBER, parts[0]):
            try:
                if len(values) == 0:
                    values.extend(map(float, parts))
                    if key is not None:
                        data[key] = values[0]
                    key = None
                    values = []
                    continue
                else:
                    raise ValueError
            except Exception:
                if key is not None:
                    data[key] = np.array(values, dtype=np.float64)
                key = parts[0]
                values = []
        else:
            values.extend(map(float, parts))

    if key is not None:
        data[key] = np.array(values, dtype=np.float64)

    return data


def parse_input_dat(file_path):
    """Parse a GKW ``input.dat`` namelist file.

    Args:
        file_path: Path to ``input.dat``.

    Returns:
        Dict of sections (lower case) to dicts of parsed values; repeated sections
        get keys with appended zeros (``species``, ``species0``, ...).
    """
    if not os.path.exists(file_path):
        return {}
    with open(file_path, encoding="utf-8") as file:
        return parse_namelist(file)


def gkw_ranks(text: str) -> int:
    """MPI ranks from the four process axes of a generated or file-backed GKW deck."""
    grid = parse_namelist(text.splitlines()).get("gridsize", {})
    ranks = [int(grid.get("n_procs_" + axis, 1)) for axis in ("s", "vpar", "mu", "sp")]
    if min(ranks) < 1:
        raise ValueError("GKW process counts must be positive")
    return math.prod(ranks)


def parse_namelist(lines):
    """Parse GKW namelist lines in file order, retaining repeated species sections."""
    parsed_data: Dict[str, Dict[str, Any]] = {}
    current_section = None
    for raw_line in lines:
        line = _strip_inline_comment(raw_line)
        if not line:
            continue

        if line.startswith("&"):
            section = line[1:].strip().lower()
            while section in parsed_data:
                section = f"{section}0"
            parsed_data[section] = {}
            current_section = section
            continue

        if line.startswith("/"):
            current_section = None
            continue

        if current_section is None:
            continue

        for assignment in _split_top_level_commas(line):
            if "=" not in assignment:
                continue
            key, value = assignment.split("=", 1)
            key = key.strip().lower()
            parsed_data[current_section][key] = _parse_namelist_value(value)

    return parsed_data


def resolve_betaprime(inp: Dict[str, Any]) -> float:
    """GKW's ``veta_prime`` from a parsed ``input.dat``, as the flux-tube case of components.f90.

    ``betaprime_type='ref'`` gives ``betaprime_ref`` (default 0); ``'sp'`` gives
    ``beta * sum_species(-de * tmp * (rlt + rln))`` over all species blocks,
    adiabatic ones included. ``'eq'`` and ``'file'`` are not supported.

    Args:
        inp: Output of :func:`parse_input_dat`.

    Returns:
        The pressure-gradient factor.
    """
    spc = inp.get("spcgeneral", {})
    bp_type = str(spc.get("betaprime_type", "ref")).strip().strip("'").strip('"').lower()
    bp_ref = as_float(spc.get("betaprime_ref", 0.0), 0.0)
    if bp_type == "ref":
        return bp_ref
    if bp_type == "sp":
        beta = as_float(spc.get("beta", spc.get("beta_ref", 0.0)), 0.0)
        species = species_blocks(inp)
        dum = 0.0
        for sp in species:
            de = as_float(sp.get("dens", 1.0), 1.0)
            tmp = as_float(sp.get("temp", 1.0), 1.0)
            rlt = as_float(sp.get("rlt", 0.0), 0.0)
            rln = as_float(sp.get("rln", 0.0), 0.0)
            dum -= de * tmp * (rlt + rln)
        return beta * dum
    raise NotImplementedError(
        f"betaprime_type='{bp_type}' is not supported (only 'ref' and 'sp')"
    )


def miller_pressure(geom):
    """Read GKW's Miller pressure convention, leaving beta_prime tied to the deck."""
    from gyaradax.geometry.spec import GRADP_TYPES

    kind = str(geom.get("gradp_type", "alpha_mhd")).strip().strip("'\"").lower()
    if kind not in GRADP_TYPES:
        raise NotImplementedError(f"gradp_type {kind!r} is not mapped")
    if kind == "beta_prime":
        return {"gradp_type": kind}
    value = as_float(geom.get("gradp"), 0.0)
    if "gradp_type" not in geom and value == 0.0:
        return {}
    return {"gradp_type": kind, "gradp": value}


def adiabatic_electrons(inp: ParsedInput) -> bool:
    """GKW defaults to kinetic electrons. SPCGENERAL takes precedence."""
    flag = inp.get("spcgeneral", {}).get("adiabatic_electrons")
    if flag is None:
        flag = inp.get("gridsize", {}).get("adiabatic_electrons")
    return as_bool(flag, False)


def _normalization_disabled(control: Mapping[str, Any]) -> bool:
    """GKW defaults to global normalization unless a mode-specific option wins."""
    return not (
        as_bool(control.get("normalized"), True)
        or as_bool(control.get("normalize_per_toroidal_mode"), False)
        or as_bool(control.get("normalize_except_one_mode"), False)
    )


def _gkw_idisp(inp: ParsedInput) -> int:
    """Only the positive GKW switches use the implemented fourth derivative."""
    value = inp.get("linear_term_switches", {}).get("idisp", 2)
    if value not in (1, 2):
        raise NotImplementedError(
            f"idisp={value} is unsupported. Negative GKW values change the derivative order"
        )
    return int(value)


def runtime_params(inp: ParsedInput) -> Dict[str, Any]:
    """Runtime controls of a GKW ``input.dat`` as typed scalars for :class:`~gyaradax.core.params.GKParams`.

    Args:
        inp: Parsed GKW namelist.

    Returns:
        Dict of GKW names (``dtim``, ``naverage``, ``non_linear``, dissipation,
        electromagnetic and collision settings, ...) to values.
    """
    control = inp.get("control", {})

    def _flt(name, default):
        return as_float(control.get(name, default), default)

    def _int(name, default):
        return as_int(control.get(name, default), default)

    def _bool(name, default):
        return as_bool(control.get(name, default), default)

    general = inp.get("spcgeneral", {})
    coll = inp.get("collisions", {})

    def _coll_bool(name, default):
        return as_bool(coll.get(name, default), default)

    collisions_on = _bool("collisions", False)
    if collisions_on:
        unsupported = {
            "lorentz": _coll_bool("lorentz", False),
            "freq_input": _coll_bool("freq_input", False),
            "selfcollcon = .false.": not _coll_bool("selfcollcon", True),
            "cons_type other than 'Xu'": str(coll.get("cons_type", "Xu")).strip("'\" ").lower()
            != "xu",
            "zeff > 1": float(coll.get("zeff", 1.0)) > 1.0,
        }
        bad = [k for k, v in unsupported.items() if v]
        if bad:
            raise NotImplementedError(f"collisions: {', '.join(bad)} not implemented in gyaradax")

    return {
        "dtim": _flt("dtim", 0.01),
        "naverage": _int("naverage", 40),
        "nl_dtim_est": _bool("nl_dtim_est", True),
        "fac_dtim_est": _flt("fac_dtim_est", 0.95),
        "fac_dtim_nl": _flt("fac_dtim_nl", 1.0),
        "disp_par": _flt("disp_par", 1.0),
        "disp_vp": _flt("disp_vp", 0.2),
        "disp_x": _flt("disp_x", 0.0),
        "disp_y": _flt("disp_y", 0.0),
        "non_linear": _bool("non_linear", False),
        "nlapar": _bool("nlapar", False),
        "nlbpar": _bool("nlbpar", False),
        "beta": float(
            inp.get("spcgeneral", {}).get(
                "beta",
                inp.get("spcgeneral", {}).get("beta_ref", 0.0),
            )
        ),
        "betaprime": resolve_betaprime(inp),
        "drift_gradp_type": str(
            inp.get("spcgeneral", {}).get("drift_gradp_type", "full_drift")
        ).strip().strip("'").strip('"').lower(),
        "idisp": _gkw_idisp(inp),
        "disable_per_ky_norm": _normalization_disabled(control),
        "vcor": as_float(inp.get("rotation", {}).get("vcor"), 0.0),
        "finit": general.get("finit", "cosine2"),
        "adiabatic_electrons": adiabatic_electrons(inp),
        "amp_init": as_float(general.get("amp_init"), 1.0e-3),
        "collisions": collisions_on,
        "coll_pitch_angle": _coll_bool("pitch_angle", True),
        "coll_en_scatter": _coll_bool("en_scatter", True),
        "coll_friction": _coll_bool("friction_coll", True),
        "coll_freq": float(coll.get("coll_freq", 0.0)),
        # GKW defaults (collisionop.f90:150-151) are .false. for both; a stock
        # GKW input omitting these keys must not be reinterpreted (worst case:
        # freq_override=True with coll_freq=0.0 silently zeroes the operator).
        "coll_freq_override": _coll_bool("freq_override", False),
        "coll_mass_conserve": _coll_bool("mass_conserve", False),
        "coll_mom_conservation": _coll_bool("mom_conservation", False),
        "coll_ene_conservation": _coll_bool("ene_conservation", False),
        "coll_rref": float(coll.get("rref", 1.0)),
        "coll_tref": float(coll.get("tref", 1.0)),
        "coll_nref": float(coll.get("nref", 1.0)),
    }


def split_species(inp, adiabatic):
    """Select the evolved species and the adiabatic response in deck order."""
    blocks = species_blocks(inp)
    count = as_int(inp.get("gridsize", {}).get("number_of_species"), 1)
    if not adiabatic:
        return blocks[:count], {}, blocks
    ions = tuple(b for b in blocks if b.get("z", 1.0) > 0)
    electrons = [b for b in blocks if b.get("z", 1.0) < 0]
    if blocks and not ions:
        raise ValueError("An adiabatic GKW run requires a kinetic ion")
    if len(electrons) > 1:
        raise ValueError("Only one adiabatic electron species is supported")
    return ions[:count], electrons[0] if electrons else {}, blocks


def species_arrays(blocks):
    """Species columns in deck order. A deck without species uses the file-backed defaults."""
    columns = dict(mas="mass", tmp="temp", de="dens", signz="z", rlt="rlt", rln="rln", uprim="uprim")
    arrays = {}
    for key, source in columns.items():
        default = 0.0 if key in ("rlt", "rln", "uprim") else 1.0
        arrays[key] = np.array([float(sp.get(source, default)) for sp in blocks] or [default])
    arrays["vthrat"] = np.sqrt(arrays["tmp"] / arrays["mas"])
    return arrays


def species_scalars(arrays):
    """Collapse single-species columns for GKParams and YAML."""
    return {key: float(values[0]) if len(values) == 1 else values for key, values in arrays.items()}


def gkw_to_yaml(gkw_dir, output_yaml):
    """Write a complete YAML run config for a GKW run directory.

    Args:
        gkw_dir: GKW run directory.
        output_yaml: Path of the config to write.
    """
    from omegaconf import OmegaConf

    if not os.path.isdir(gkw_dir):
        raise FileNotFoundError(f"GKW run directory {gkw_dir} not found")

    from gyaradax.core.params import gkparams_from_input_and_geometry
    from gyaradax.geometry.geom import geometry_spec_from_namelist

    deck = parse_input_dat(os.path.join(gkw_dir, "input.dat"))
    control = deck.get("control", {})
    spec = geometry_spec_from_namelist(deck, gkw_dir)
    geom = load_geom_dat_file(os.path.join(gkw_dir, "geom.dat"))

    def scalar(key, default):
        return float(np.asarray(geom.get(key, default)).item())

    geometry = {
        "geometry_model": spec.model,
        "shat": scalar("shat", spec.shat),
        "q": scalar("q", spec.q),
        "eps": scalar("eps", spec.eps),
        "Rref": abs(scalar("Rref", spec.Rref)),
        "signB": spec.signB,
        "signJ": spec.signJ,
        "kxmax": float(spec.kxmax),
        "kymax": float(np.max(np.abs(grid_axis(os.path.join(gkw_dir, "krho")) / scalar("kthnorm", 1.0)))),
        **spec.model_params,
    }
    if spec.model == "miller":
        # Keep the source convention so editing physics.betaprime also updates the equilibrium.
        geometry.pop("gradp", None)
        geometry.update(miller_pressure(deck["geom"]))
    params = gkparams_from_input_and_geometry(deck, geometry)
    solver_keys = (
        "dt", "naverage", "disp_par", "disp_vp", "disp_x", "disp_y", "idisp",
        "non_linear", "adaptive_dt", "fac_dtim_est", "fac_dtim_nl", "finit",
        "amp_init", "nlapar", "nlbpar", "disable_per_ky_norm",
    )
    physics_keys = (
        "rlt", "rln", "mas", "tmp", "de", "signz", "vthrat", "vcor", "uprim",
        "beta", "betaprime", "drift_gradp_type",
    )
    grid_keys = ("nvpar", "nmu", "ns", "nkx", "nky", "krhomax", "ikxspace", "nperiod", "vpar_max")
    config = {
        "run": {
            "name": os.path.basename(os.path.normpath(gkw_dir)),
            "data_dir": os.path.abspath(gkw_dir),
        },
        "solver": {
            **{k: getattr(params, k) for k in solver_keys},
            "n_steps": int(control["ntime"]) * params.naverage if "ntime" in control else 400,
            "dump_interval": as_int(control.get("ndump_ts"), 3),
        },
        "physics": {k: np.asarray(getattr(params, k)).tolist() for k in physics_keys},
        "geometry": geometry,
        "grid": {
            **{k: getattr(spec, k) for k in grid_keys},
            "adiabatic_electrons": params.adiabatic_electrons,
        },
    }
    for key in ("tmp_e", "de_e"):
        if getattr(params, key) is not None:
            config["physics"][key] = getattr(params, key)
    if params.collisions:
        keys = ("pitch_angle", "en_scatter", "friction", "freq_override", "mass_conserve")
        keys += ("mom_conservation", "ene_conservation", "rref", "nref", "tref")
        coll = {"enabled": True, **{k: getattr(params, f"coll_{k}") for k in keys}}
        if params.coll_freq_override:
            coll["freq"] = params.coll_freq
        # GKW can include collision partners that are absent from the evolved grid.
        if params.coll_bg_mas is not None and len(params.coll_bg_mas) > np.size(params.mas):
            coll["background"] = {
                name: getattr(params, f"coll_bg_{name}").tolist()
                for name in ("mas", "signz", "tmp", "de")
            }
        config["collisions"] = coll

    conf = OmegaConf.create(config)
    OmegaConf.save(conf, output_yaml)
    print(f"successfully converted {gkw_dir} to {output_yaml}")


def load_geometry(directory, *, input_data=None):
    """Load GKW geometry and physics arrays, reusing an already parsed deck when available."""
    from gyaradax.geometry.loaded import geometry_from_gkw_files

    if input_data is None:
        input_data = parse_input_dat(os.path.join(directory, "input.dat"))
    return geometry_from_gkw_files(directory, input_data)


def run_inputs(directory, **overrides):
    """Resolve file-backed geometry, solver parameters and controls from one GKW deck."""
    from gyaradax.core.params import gkparams_from_input_and_geometry

    deck = parse_input_dat(os.path.join(directory, "input.dat"))
    geometry = load_geometry(directory, input_data=deck)
    params = gkparams_from_input_and_geometry(deck, geometry, **overrides)
    return geometry, params, deck.get("control", {})
