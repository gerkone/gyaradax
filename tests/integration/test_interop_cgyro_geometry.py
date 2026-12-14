"""Compare the translated CGYRO pressure gradient with a gacode GEO calculation."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.params import GKParams
from gyaradax.geometry import geometry_spec_from_config, get_geometry_model
from gyaradax.geometry.tensors import _calc_geom_tensors
from gyaradax.interop import cgyro, config_from_case
from gyaradax.operators.prepare.species import SpeciesLayout, species_coefficients

GEO_DECK = dict(
    rmin=0.5,
    rmaj=3.0,
    q=2.0,
    s=1.0,
    kappa=1.6,
    s_kappa=0.15,
    delta=0.3,
    s_delta=0.25,
    shift=-0.15,
    beta_star=0.04,
)
SHAPE = dict(
    kappa=GEO_DECK["kappa"],
    delta=GEO_DECK["delta"],
    square=0.0,
    skappa=GEO_DECK["s_kappa"],
    sdelta=GEO_DECK["s_delta"] / math.sqrt(1.0 - GEO_DECK["delta"] ** 2),
    ssquare=0.0,
    Zmil=0.0,
    dRmil=GEO_DECK["shift"],
    dZmil=0.0,
)
SURFACE = dict(q=GEO_DECK["q"], shat=GEO_DECK["s"], eps=GEO_DECK["rmin"] / GEO_DECK["rmaj"])
# gacode geo of cgyro 925525eb at 64001 points for the deck above; s_geo is its normalised int g_theta/b
GEO_RMAJ = GEO_DECK["rmaj"]
GEO_BETA_STAR = GEO_DECK["beta_star"]
GEO_F = 1.6958242412727902
S_GEO = [
    -0.40381711603111337,
    -0.29697260603301195,
    -0.16379347528510974,
    -0.06298229415388817,
    0.0,
    0.0469740665131479,
    0.14660266446403503,
    0.28107283994899285,
    0.4187959893405387,
]
GEO = {
    "b": [
        0.6684621342949351,
        0.6185760152927655,
        0.541680428976406,
        0.5004246017387061,
        0.4917544640013898,
        0.49666325140334766,
        0.5329826470621357,
        0.6093309375293617,
        0.6728953547753193,
    ],
    "dbdt": [
        -0.048034916260371506,
        -0.09058262685967647,
        -0.08959985146121101,
        -0.042705677568344286,
        -1.739113715505062e-13,
        0.032451406518401206,
        0.08416326521310362,
        0.09417657010553689,
        0.040611181078683785,
    ],
    "g_theta": [
        1.0231188532316926,
        0.9974348376710208,
        0.9519043177148352,
        0.8244326403810858,
        0.7802504162155385,
        0.8061670981049636,
        0.934339971787585,
        0.9966916290115897,
        1.0291760100777676,
    ],
    "grad_r": [
        0.7363084709817139,
        0.5019388478675034,
        0.8407107660469301,
        1.1149727830445781,
        1.1764705882352942,
        1.1415402815091766,
        0.8959997895451023,
        0.5100310269611346,
        0.7732440861148872,
    ],
    "gq": [
        0.9078560968686368,
        1.2323732620418046,
        0.6443124687782574,
        0.4488222577767921,
        0.4179912944011814,
        0.4350816694717468,
        0.5948468446081205,
        1.1946938624659749,
        0.870223732869545,
    ],
    "captheta": [
        -2.4944383897119504,
        -0.40874580500739166,
        0.5221050227062889,
        0.2458384581353901,
        9.010674490079508e-13,
        -0.17982021691776395,
        -0.512875471535868,
        0.19076010553055106,
        2.7662987126435565,
    ],
    "gsin": [
        -0.32352301249927845,
        -0.9920357583253359,
        -0.7010275311427195,
        -0.31487512672435736,
        -1.3066985915608648e-12,
        0.2408052891402682,
        0.6397458914335644,
        1.0312003881895286,
        0.257218774311208,
    ],
    "gcos1": [
        -1.0916987793385784,
        -0.37530827921052184,
        0.6300607420223163,
        0.8731697219037159,
        0.9486157701224556,
        0.9035069235214366,
        0.678489878462943,
        -0.1745800048215855,
        -1.1161861205002863,
    ],
    "gcos2": [
        -0.09886838151206302,
        -0.07870746168983009,
        -0.17191412851243146,
        -0.26713956363176616,
        -0.2919010805561485,
        -0.2776632718199471,
        -0.18924874990980572,
        -0.08242166600874258,
        -0.10246435180261212,
    ],
}


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_beta_star_map_matches_cgyro_geo(tmp_path):
    """gyaradax Miller with gradp_type beta_prime and betaprime = -beta_* RMAJ b_u^2 against GEO numbers."""
    model = get_geometry_model("miller")
    sgrid = jnp.asarray(S_GEO)
    cg0 = model.continuous_geometry(
        sgrid=sgrid, nperiod=1, signB=1.0, signJ=1.0, model_params=SHAPE, **SURFACE
    )
    q, eps = SURFACE["q"], SURFACE["eps"]
    b_u = q * float(cg0["dpfdpsi"]) / eps
    assert b_u == pytest.approx(GEO_RMAJ / GEO_F, rel=1e-8)
    native = {
        "NU_EE": 0.0,
        "RMIN": GEO_DECK["rmin"],
        "RMAJ": GEO_RMAJ,
        "Q": q,
        "S": SURFACE["shat"],
        "KAPPA": SHAPE["kappa"],
        "S_KAPPA": SHAPE["skappa"],
        "DELTA": SHAPE["delta"],
        "S_DELTA": GEO_DECK["s_delta"],
        "SHIFT": SHAPE["dRmil"],
        "BETAE_UNIT": GEO_BETA_STAR / 2.0,
        "DENS_1": 1.0,
        "DLNNDR_1": 0.5,
        "DLNTDR_1": 0.5,
        "DLNNDR_AE": 0.5,
        "DLNTDR_AE": 0.5,
    }
    path = tmp_path / "input.cgyro"
    path.write_text("".join(f"{key}={value}\n" for key, value in native.items()))
    case = cgyro.read_input(str(path))
    betaprime = case.betaprime
    assert betaprime == pytest.approx(-GEO_BETA_STAR * GEO_RMAJ * b_u**2)
    spec = geometry_spec_from_config(config_from_case(case))
    cg = model.continuous_geometry(
        sgrid=sgrid, nperiod=1, signB=1.0, signJ=1.0, model_params=spec.model_params, **SURFACE
    )
    efun3, dfun, *_ = _calc_geom_tensors(cg)
    geo = {k: np.asarray(v) for k, v in GEO.items()}
    bn, metric, kq = np.asarray(cg["bn"]), np.asarray(cg["metric"]), q / (2.0 * math.pi * eps)
    curv = geo["gcos1"] + geo["gcos2"] + geo["captheta"] * geo["gsin"]
    checks = {
        "|B|": (bn, b_u * geo["b"]),
        "trapping": (cg["gfun"], geo["dbdt"] / (geo["b"] * q * geo["g_theta"])),
        "g^psipsi": (metric[:, 0, 0], geo["grad_r"] ** 2),
        "g^zetazeta": (metric[:, 1, 1], kq**2 * geo["gq"] ** 2 * (1.0 + geo["captheta"] ** 2)),
        "g^psizeta": (metric[:, 0, 1], kq * geo["grad_r"] * geo["gq"] * geo["captheta"]),
        "D^psi": (np.asarray(dfun[:, 0]) * bn, -geo["grad_r"] * geo["gsin"]),
        "D^zeta": (np.asarray(dfun[:, 1]) * bn, -kq * geo["gq"] * curv),
    }
    for k, (a, b) in checks.items():
        assert _rel(a, b) < 1e-4, f"{k}: {_rel(a, b):.2e}"

    # pressure term of the curvature drift in precompute: bn drift_y(vpar 1) - drift_y(mu 1)
    def drift(vp, mu):
        geometry = dict(
            bn=cg["bn"],
            ffun=cg["ffun"],
            gfun=cg["gfun"],
            efun=-efun3[:, 0, 1],
            dfun=dfun,
            little_g=jnp.ones((len(S_GEO), 3)),
            vpgr=jnp.array([vp]),
            mugr=jnp.array([mu]),
        )
        sp, _ = species_coefficients(
            geometry,
            GKParams(betaprime=betaprime),
            SpeciesLayout.ADIABATIC,
            jnp.zeros(1),
            jnp.zeros(1),
        )
        return np.asarray(sp.drift_y).ravel()

    vp2 = drift(1.0, 0.0)
    bmu = drift(0.0, 1.0)
    assert _rel(vp2 * bn - bmu, kq * geo["gq"] * geo["gcos2"]) < 1e-4
