"""Initial distribution profiles for gyrokinetic simulations."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import GKParams
from gyaradax.operators.ampere import maxwellian
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.sharding import GridShape, build_mesh, distribution_sharding, grid_shape_from
from gyaradax.solver.rk4 import normalize_per_ky


def init_f(
    geometry: dict[str, jnp.ndarray],
    finit: str = "cosine2",
    amp_init_real: float = 1.0e-4,
    amp_init_imag: float = 0.0,
    normalize_per_toroidal_mode: bool = False,
    norm_eps: float = 1.0e-14,
    n_species: int | None = None,
    seed: int = 42,
    *,
    params: GKParams | None = None,
) -> jnp.ndarray:
    """Initial distribution function, as GKW ``init_fdis``.

    ``finit`` modes: ``cosine2`` (default, ``amp (cos 2 pi s + 1)``, flat in
    velocity), ``cosine`` (``amp cos 2 pi s``), ``cosine3`` (as ``cosine2`` times
    the Maxwellian), ``sine`` (``amp de (sin 2 pi s + 1)``), ``noise`` (uniform in
    [-1, 1]), ``gnoise`` (Gaussian) and ``zonal`` (Rosenbluth-Hinton test:
    ky = 0, kx = +-1, Maxwellian weight). The zonal mode is zeroed except for ``zonal``,
    which skips normalisation.

    Args:
        geometry: Geometry dict.
        finit: Initial condition.
        amp_init_real: Real part of the amplitude.
        amp_init_imag: Imaginary part of the amplitude.
        normalize_per_toroidal_mode: Normalise every ky to unit amplitude.
        norm_eps: Amplitude floor of that normalisation.
        n_species: Species count for standalone profiles without ``params``.
        seed: Seed of the noise modes.
        params: Run parameters; a multi-GPU mesh in them shards the output.

    Returns:
        The distribution, 5D or 6D, complex128.
    """
    if params is None:
        mesh = None
        count = 1 if n_species is None else n_species
        kinetic = count > 1
        grid = GridShape(
            count, *(len(geometry[k]) for k in ("intvp", "intmu", "ints", "kxrh", "krho"))
        )
    else:
        if n_species is not None:
            raise ValueError(
                "Supply either params or n_species. The run parameters specify species."
            )
        mesh = build_mesh(params.execution)
        kinetic = not params.physics.adiabatic_electrons
        grid = grid_shape_from(params, geometry)
        geometry = species_geometry(geometry, params)
        if not kinetic:
            geometry = {**geometry, "de": params.physics.de}
    shape = grid.distribution_shape(kinetic=kinetic)
    iy0 = _zonal_index(geometry) if grid.nky > 1 or finit == "zonal" else 0
    ix0 = int(np.argmin(np.abs(np.asarray(geometry["kxrh"])))) if finit == "zonal" else 0

    normalize = finit != "zonal" and normalize_per_toroidal_mode
    if normalize:
        norm_params = (
            replace(params, norm_eps=norm_eps) if params is not None
            else GKParams(norm_eps=norm_eps, adiabatic_electrons=not kinetic)
        )
        pre = (
            stage_coefficients(geometry, norm_params)
            if norm_params.physics.nlbpar or norm_params.constrained_origin else None
        )

    def initialize(geom, real, imag, key):
        df = _distribution(geom, finit, real, imag, key, shape, ix0, iy0)
        if normalize:
            df, _, _ = normalize_per_ky(df, geom, norm_params, pre)
        return df

    if mesh is not None:
        # shard the random draw and the phase-space array together
        initialize = jax.jit(initialize, out_shardings=distribution_sharding(mesh, grid, shape))
    return initialize(geometry, amp_init_real, amp_init_imag, seed)


def _distribution(geometry, finit, amp_init_real, amp_init_imag, seed, shape, ix0, iy0):
    ns, nkx, nky = shape[-3:]
    kinetic = len(shape) == 6
    n_species = shape[0] if kinetic else 1
    sgrid = jnp.asarray(geometry.get("sgrid", jnp.linspace(-0.5, 0.5, ns)), dtype=jnp.float64)
    amp = jnp.asarray(amp_init_real, dtype=jnp.float64) + 1j * jnp.asarray(
        amp_init_imag, dtype=jnp.float64
    )

    match finit:
        case "noise" | "gnoise":
            key = jax.random.PRNGKey(seed)
            k1, k2 = jax.random.split(key)
            if finit == "gnoise":
                noise_real = jax.random.normal(k1, shape)
                noise_imag = jax.random.normal(k2, shape)
            else:
                noise_real = jax.random.uniform(k1, shape, minval=-1.0, maxval=1.0)
                noise_imag = jax.random.uniform(k2, shape, minval=-1.0, maxval=1.0)
            df = amp * (noise_real + 1j * noise_imag)

        case "cosine2" | "cosine3":
            prof_s = amp * (jnp.cos(2.0 * jnp.pi * sgrid) + 1.0)
            if finit == "cosine3":
                prof_s = _maxwellian(geometry) * prof_s
            df = jnp.broadcast_to(prof_s[..., None, None], shape)

        case "cosine":
            prof_s = amp * jnp.cos(2.0 * jnp.pi * sgrid)
            df = jnp.broadcast_to(prof_s[:, None, None], shape)

        case "sine":
            de = jnp.atleast_1d(jnp.asarray(geometry.get("de", 1.0), dtype=jnp.float64))
            prof_s = amp * (jnp.sin(2.0 * jnp.pi * sgrid) + 1.0)
            density = de[:, None, None, None] if kinetic else de[0]
            df = jnp.broadcast_to((prof_s * density)[..., None, None], shape)

        case "zonal":
            # ion modes kx = ±1 for the Rosenbluth-Hinton test (GKW init.f90)
            envelope = _maxwellian(geometry)
            if kinetic:
                signz = jnp.asarray(geometry.get("signz", jnp.ones(n_species)))
                envelope = jnp.where(signz[..., None, None, None] > 0, envelope, 0.0)
            df = jnp.zeros(shape, dtype=jnp.complex128)
            if ix0 > 0:
                df = df.at[..., ix0 - 1, iy0].set(-1j * amp * envelope / 2.0)
            if ix0 < nkx - 1:
                df = df.at[..., ix0 + 1, iy0].set(1j * amp * envelope / 2.0)
            return df

        case _:
            raise ValueError(f"unknown finit: {finit}")

    df = df.astype(jnp.complex128)

    return df.at[..., iy0].set(0.0) if nky > 1 else df


def _zonal_index(geometry):
    if "iyzero" in geometry:
        return int(np.asarray(geometry["iyzero"]))
    return int(np.argmin(np.abs(np.asarray(geometry["krho"]))))


def _maxwellian(geometry):
    vpgr = jnp.asarray(geometry["vpgr"], dtype=jnp.float64)
    mugr = jnp.asarray(geometry["mugr"], dtype=jnp.float64)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64)

    return maxwellian(vpgr[:, None, None] ** 2, bn, mugr[None, :, None])
