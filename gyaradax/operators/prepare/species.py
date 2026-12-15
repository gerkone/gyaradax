"""Species and phase-space broadcasting for linear coefficients."""

from enum import Enum

import jax.numpy as jnp

from gyaradax.core.config import DriftGradPType, Native
from gyaradax.core.constants import EPS
from gyaradax.core.params import GKParams
from gyaradax.core.state import SpeciesCoefficients
from gyaradax.operators.ampere import maxwellian
from gyaradax.operators.bessel import j0


class SpeciesLayout(Enum):
    """Broadcast prefix before (vpar, mu, s, kx, ky), even for one kinetic species."""

    ADIABATIC = ()
    KINETIC = (1,)

    @property
    def velocity_axes(self):
        start = len(self.value)
        return start, start + 1

    def vpar(self, array):
        return jnp.reshape(array, self.value + (-1, 1, 1, 1, 1))

    def mu(self, array):
        return jnp.reshape(array, self.value + (1, -1, 1, 1, 1))

    def along_s(self, array):
        return jnp.reshape(array, self.value + (1, 1, -1, 1, 1))


def species_geometry(geometry, params: GKParams):
    """Use physical species data even when the equilibrium contains placeholders."""
    if params.physics.adiabatic_electrons:
        return geometry
    return {
        **geometry,
        **{
            name: jnp.asarray(getattr(params.physics, name), dtype=jnp.float64).reshape(-1)
            for name in ("mas", "signz", "tmp", "de", "vthrat", "rlt", "rln")
        },
    }


def species_coefficients(geometry, params: GKParams, layout: SpeciesLayout, kx, ky):
    """Build drifts, drives, streaming and damping on the selected phase space."""
    vpgr = jnp.asarray(geometry["vpgr"], dtype=jnp.float64)
    mugr = jnp.asarray(geometry["mugr"], dtype=jnp.float64)
    bn = jnp.asarray(geometry["bn"], dtype=jnp.float64)
    little_g = jnp.asarray(geometry["little_g"], dtype=jnp.float64)
    dfun = jnp.asarray(geometry.get("dfun", jnp.zeros((bn.size, 3))), dtype=jnp.float64)
    hfun = jnp.asarray(geometry["hfun"], dtype=jnp.float64) if "hfun" in geometry else None
    bt_frac = jnp.asarray(geometry["bt_frac"], dtype=jnp.float64) if "bt_frac" in geometry else None
    rfun = jnp.asarray(geometry["rfun"], dtype=jnp.float64) if "rfun" in geometry else None

    vp2 = layout.vpar(vpgr**2)
    vp = layout.vpar(vpgr)
    mu = layout.mu(mugr)
    along_s = layout.along_s
    bn_b = along_s(bn)
    ffun_b = along_s(jnp.asarray(geometry["ffun"], dtype=jnp.float64))
    gfun_b = along_s(jnp.asarray(geometry.get("gfun", jnp.zeros_like(bn)), dtype=jnp.float64))
    efun_b = along_s(jnp.asarray(geometry.get("efun", jnp.ones_like(bn)), dtype=jnp.float64))
    kx_b = jnp.reshape(kx, layout.value + (1, 1, 1, -1, 1))
    ky_b = jnp.reshape(ky, layout.value + (1, 1, 1, 1, -1))

    values = (
        params.physics.mas,
        params.physics.signz,
        params.physics.vthrat,
        params.physics.tmp,
        params.physics.de,
        params.physics.rln,
        params.physics.rlt,
    )
    uprim = jnp.asarray(params.physics.uprim, dtype=jnp.float64).reshape(-1)
    match layout:
        case SpeciesLayout.ADIABATIC:
            mas, signz, vthrat, tmp, de, rln, rlt = values
            uprim = uprim[0]
            species_shape = ()
        case SpeciesLayout.KINETIC:
            nsp = jnp.asarray(params.physics.mas).size
            shape = (nsp, 1, 1, 1, 1, 1)
            mas, signz, vthrat, tmp, de, rln, rlt = (
                jnp.asarray(value, dtype=jnp.float64).reshape(shape) for value in values
            )
            uprim = jnp.broadcast_to(uprim, (nsp,)).reshape(shape)
            species_shape = (nsp,)

    sz = jnp.where(jnp.abs(signz) < EPS, 1.0, signz)
    krloc_sq = (
        ky_b**2 * along_s(little_g[:, 0])
        + 2.0 * ky_b * kx_b * along_s(little_g[:, 1])
        + kx_b**2 * along_s(little_g[:, 2])
    )
    krloc = jnp.sqrt(jnp.maximum(krloc_sq, EPS))

    b_arg = (
        mas * vthrat * krloc * jnp.sqrt(jnp.maximum(2.0 * mu / jnp.maximum(bn_b, EPS), EPS)) / sz
    )
    bessel = j0(b_arg)

    # Maxwellian (GKW init.f90:1977-1979): fmax = (de/dgrid)*exp(-vp²-2*B*mu)/π^{3/2}.
    # GKW always sets tmp/tgrid = 1, so no t_rat appears. vpgr is in species-normalized
    # units (v_ths); streaming = vthrat*vpgr gives v in v_thi.
    fmax = maxwellian(de, params.numerics.dgrid, vp2, bn_b, mu)
    et = (vp2 + 2.0 * bn_b * mu) - 1.5
    # rotation: uprim (toroidal velocity gradient) drive in the Maxwellian
    # gradient bracket (GKW dmaxwel, linear_terms.f90:4769-4771):
    # 2*sqrt(mas*tgrid)*bt_frac*rfun*uprim*vpar/tmp; with gyaradax's
    # tgrid(is)=tmp(is) convention this is 2*bt_frac*rfun*uprim*vpar/vthrat.
    up_drive = 0.0
    if hfun is not None and bt_frac is not None and rfun is not None:
        up_drive = 2.0 * along_s(bt_frac * rfun) * uprim * vp / vthrat
    gradient = (rln + rlt * et + up_drive) * fmax

    # drifts: GKW drift() scales by tgrid(is) = tmp(is) (linear_terms.f90:4154-4156).
    ed = vp2 + bn_b * mu
    drift_x = tmp * ed * along_s(dfun[:, 0]) / sz
    drift_y = tmp * ed * along_s(dfun[:, 1]) / sz
    # beta-prime: finite-beta pressure-gradient correction of the curvature
    # drift (GKW drift(), linear_terms.f90:4186-4197):
    #   drift_x += tgrid*vpgr^2*veta_prime*efun(1,1)/bn^2
    #   drift_y += tgrid*vpgr^2*veta_prime*efun(1,2)/bn^2
    # (with vpgr^2 -> vpgr^2 + bn*mugr for drift_gradp_type='curv_only'),
    # divided by signz with the rest of the drift. efun(1,1)=E^psi,psi is
    # identically zero (geom.f90:3259/3526; E is antisymmetric by
    # construction, see tensors.py), so the drift_x correction vanishes and
    # only drift_y picks up the term. The 1D geometry 'efun' passed in here
    # is -efun(1,2) (assembly.py / loaded.py store the negated E^psi,zeta
    # for the drive-term convention), hence the minus sign below.
    betaprime = params.physics.betaprime
    gradp_type = params.physics.drift_gradp_type
    # betaprime is a static field (python float); skip entirely when zero so
    # the default is a strict no-op (bit-identical drift coefficients).
    if not (isinstance(betaprime, (int, float)) and betaprime == 0.0):
        betaprime = jnp.asarray(betaprime, dtype=jnp.float64)
        ed_bp = vp2 if gradp_type is DriftGradPType.FULL_DRIFT else ed
        drift_y = drift_y + tmp * ed_bp * betaprime * (-efun_b) / bn_b**2 / sz
    # rotation: Coriolis drift (GKW drift(), linear_terms.f90:4200-4203):
    # 2*mas*vthrat*vpar*vcor*hfun / signz, added to the curvature drift.
    if hfun is not None:
        vcor = jnp.asarray(params.physics.vcor, dtype=jnp.float64)
        drift_x = drift_x + 2.0 * mas * vthrat * vp * vcor * along_s(hfun[:, 0]) / sz
        drift_y = drift_y + 2.0 * mas * vthrat * vp * vcor * along_s(hfun[:, 1]) / sz

    upar = -ffun_b * vthrat * vp
    utrap = vthrat * mu * bn_b * gfun_b

    # GKW linear_terms.f90:643,911. Use global grid RMS when supplied.
    if "vpgr_rms" in geometry:
        vp_rms = jnp.asarray(geometry["vpgr_rms"], dtype=jnp.float64)
        mu_rms = jnp.asarray(geometry.get("mugr_rms", 1.0), dtype=jnp.float64)
    else:
        vp_rms = jnp.sqrt(jnp.mean(vpgr**2))
        mu_rms = jnp.sqrt(jnp.mean(mugr**2))
    idisp = jnp.asarray(params.numerics.idisp, dtype=jnp.int32)
    use_abs = jnp.logical_or(jnp.equal(idisp, 1), jnp.equal(idisp, -1))
    abs_par = jnp.where(use_abs, jnp.abs(upar), jnp.abs(ffun_b * vthrat * vp_rms))
    abs_vp = jnp.where(use_abs, jnp.abs(utrap), jnp.abs(vthrat * bn_b * gfun_b * mu_rms))

    native = isinstance(params.numerics.parallel, Native)
    species = SpeciesCoefficients(
        bessel=bessel,
        fmaxwl=fmax,
        drift_x=drift_x,
        drift_y=drift_y,
        upar=upar,
        utrap=utrap,
        abs_dum2_par=abs_par,
        abs_dum2_vp=abs_vp,
        tmp0=jnp.asarray(tmp, dtype=jnp.float64).reshape(species_shape),
        signz0=jnp.asarray(signz, dtype=jnp.float64).reshape(species_shape),
        dmaxwel_fm_ek=gradient * (efun_b * ky_b) if native else None,
        drive_per_ky=None if native else gradient * efun_b,
    )
    term7 = -signz * ffun_b * vthrat * vp * fmax / tmp if native else None
    return species, term7
