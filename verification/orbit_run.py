"""Orbit experiments with a field solve, linear stage and RK4 step."""

import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.fields import _compute_fields
from verification import orbit_theory as ot
from verification.operators import Collocated
from verification.wave_run import integrate


def configuration(
    case,
    *,
    ns=None,
    nvpar=None,
    nmu=None,
    vpmax=None,
    closure="sbp_4_2_linked",
    damping="curvature",
    strength=0.0,
    **options,
):
    if case not in ot.CASES:
        raise ValueError(f"Unknown orbit experiment {case}")
    linked = case in ("P2", "P3", "P4")
    mirror = case.startswith(("M", "T"))
    defaults = {}
    if linked:
        defaults.update(direction=1, shear=1, field_sign=1)
        if case == "P4":
            defaults.update(branch="fast")
        else:
            defaults.update(blocks=3, iy=1)
    if case == "P1":
        defaults.update(harmonic=1)
    if case in ("D1", "D2"):
        defaults.update(drift="combined", charge=1, temperature=1.0)
    if case == "M1":
        defaults.update(profile="maxwell")
    if case in ("M2", "M4"):
        defaults.update(bounces=1)
    if case == "M3":
        variant = options.get("variant", "M3d")
        if variant not in ot.M3_VARIANTS:
            raise ValueError("Invalid M3 variant")
        defaults.update(variant=variant)
        if variant in ("M3b", "M3c"):
            defaults.update(pitch=0.95)
            ns = 384 if ns is None else ns
            nvpar = 1024 if nvpar is None else nvpar
            vpmax = 1.5 if vpmax is None else vpmax
    if case == "T1":
        defaults.update(geometry="circ", pitch=0.55)
    if options.keys() - defaults.keys():
        raise ValueError(f"Unused options for {case}: {sorted(options.keys() - defaults.keys())}")
    defaults.update(options)
    if case == "P4":
        defaults.update(blocks=2, iy=1)
    if linked:
        if nvpar is not None or vpmax is not None or nmu is not None:
            raise ValueError("Packets use fixed velocities +/-1 and fixed mu quadrature")
        nvpar, vpmax, nmu = 2, 2.0, 4 if case == "P4" else 1
        if defaults["blocks"] < 2 or defaults["iy"] < 1:
            raise ValueError("Expected at least two blocks and positive toroidal index")
    if mirror and nmu is not None:
        raise ValueError("Mirror tests use a single prescribed mu=1/2")
    if ns is None:
        ns = 32
    if nvpar is None:
        nvpar = 64 if mirror else (2 if case == "D3" else 24)
    if nmu is None:
        nmu = 1 if mirror else 8
    if vpmax is None:
        vpmax = 2.0 if case == "D3" else (2.5 if mirror and case != "M1" else 4.0)
    pitch = defaults.get("pitch", 0.5)
    if (
        not np.isfinite(defaults.get("temperature", 1))
        or defaults.get("temperature", 1) <= 0
        or not defaults.get("charge", 1)
    ):
        raise ValueError("Expected positive temperature and nonzero charge")
    if mirror and (nvpar < 4 or vpmax <= 1):
        raise ValueError("Mirror tests require at least four velocity cells and vpmax>1")
    if case == "D1" and nvpar == 2 and nmu == 1:
        raise ValueError("D1 needs two independent velocity coordinates")
    if not np.isfinite(pitch) or pitch <= 0 or pitch == 1:
        raise ValueError("Pitch must be positive and off the separatrix")
    if (
        ns < 8
        or nvpar < 2
        or nmu < 1
        or not np.isfinite(vpmax)
        or vpmax <= 0
        or not np.isfinite(strength)
        or strength < 0
        or defaults.get("bounces", 1) < 1
        or not 0 < defaults.get("harmonic", 1) < ns / 2
    ):
        raise ValueError("Invalid grid, harmonic, damping or bounce count")
    meta = dict(
        case=case,
        code="gyaradax",
        parallel_closure=closure,
        sbp_damping=damping,
        disp_par=strength,
        ns=ns,
        nvpar=nvpar,
        nmu=nmu,
        vpmax=vpmax,
        **defaults,
    )
    if case == "M3":
        meta["midplane_support_intervals"] = ot.midplane_intervals(meta)
    return meta


def packet_indices(m):
    """Order the prescribed Fourier indices along the direction of propagation."""
    stride = 2 if m["case"] == "P4" else 1
    ix = np.arange(m.get("blocks", 1)) * stride * m.get("iy", 1)
    if "blocks" in m and m["shear"] * m["field_sign"] * m["direction"] < 0:
        ix = ix[::-1]
    return ix


def production(m):
    """Return the production closure recorded in the configuration."""
    return Collocated(m["parallel_closure"], m["sbp_damping"], m["disp_par"])


def setup(m, operator=None):
    operator = production(m) if operator is None else operator
    case, ns = m["case"], m["ns"]
    stride = 2 if case == "P4" else 1
    ix = packet_indices(m)
    span = int(ix.max())
    nx = span + 1 + span % 2
    ny = m.get("iy", 1) + 1
    shape = {"kappa": ot.KAPPA} if m.get("geometry") == "miller" else {}
    g = compute_geometry(
        ot.Q,
        m.get("shear", 0),
        ot.EPS,
        ns,
        nx,
        ny,
        m["nvpar"],
        m["nmu"],
        vpar_max=m["vpmax"],
        krhomax=ot.KTH,
        ikxspace=stride,
        signB=m.get("field_sign", 1),
        geom_type=m.get("geometry", "circ"),
        **shape,
    )
    if case.startswith(("M", "T")):
        g.update(mugr=jnp.array([ot.MU]), intmu=jnp.array([2 * jnp.pi]))
    beta_prime = 0.0
    if case != "T1":
        s = g["sgrid"]
        b, db = jnp.ones(ns), jnp.zeros(ns)
        if case in ("M1", "M3"):
            b, db = 1 + jnp.sin(jnp.pi * s) ** 2, jnp.pi * jnp.sin(2 * jnp.pi * s)
        elif case in ("M2", "M4"):
            b, db = 1 + (ot.OMEGA * s) ** 2, 2 * ot.OMEGA**2 * s
        drift = jnp.zeros(ns)
        if case in ("D1", "D2"):
            a, common = ot.DRIFTS[m["drift"]]
            drift = jnp.full(ns, common)
            beta_prime = a - common
        if case == "D3":
            drift = 0.5 + 0.4 * jnp.cos(2 * jnp.pi * s)
        g.update(
            bn=b,
            gfun=db / b,
            ffun=jnp.ones(ns),
            efun=-jnp.ones(ns),
            dfun=jnp.zeros_like(g["dfun"]).at[:, 1].set(drift),
            little_g=jnp.tile(jnp.array([1.0, 0.0, 1.0]), (ns, 1)),
            krho=jnp.arange(ny, dtype=float),
            kthnorm=jnp.array(1.0),
        )
        if case == "P4":
            g.update(kxrh=jnp.array([-0.18, 0.0, 0.18]), krho=jnp.array([0.0, 0.24]))
        for key in ("bn", "ffun", "little_g"):
            g.pop("face_" + key)
    if case == "P4":
        temps = jnp.ones(2)
        species = {
            "mas": jnp.array([1.0, 0.04]),
            "signz": jnp.array([1.0, -1.0]),
            "de": jnp.ones(2),
            "vthrat": jnp.array([1.0, 5.0]),
            "nlapar": True,
            "beta": 0.01,
        }
    else:
        temps = jnp.array([m.get("temperature", 1.0)] * 2 + [1.0])
        species = {
            "mas": temps,
            "signz": m.get("charge", 1) * jnp.array([1.0, 1.0, -1.0]),
            "de": jnp.array([0.5, 0.5, 1.0]),
            "vthrat": jnp.ones(3),
        }
    n = len(species["mas"])
    p = GKParams(
        backend="jax",
        **operator.parameters,
        disp_x=0.0,
        disp_y=0.0,
        disp_vp=0.0,
        adiabatic_electrons=False,
        tmp=temps,
        rln=jnp.zeros(n),
        rlt=jnp.zeros(n),
        betaprime=beta_prime,
        disable_per_ky_norm=True,
        mixed_precision=False,
        **species,
    )
    return operator.geometry(g), p, ix


def packet_initial(m, shape, nodes):
    """Sample the signed packet of each turn at positions in cells from its lower end."""
    ix = packet_indices(m)
    direction = m["direction"]
    position = direction * (np.asarray(nodes) / m["ns"] - 0.5)
    xy = ot.packet(position[:, None] + np.arange(len(ix)))
    initial = np.zeros((*shape[:-3], len(nodes), *shape[-2:]), complex)
    if m["case"] == "P4":
        initial[..., -1][..., ix] = ot.mode(m)[1][..., None, None] * xy
    else:
        initial[0, int(direction > 0), 0, :, :, -1][:, ix] = xy
        initial[1] = -initial[0]
    return initial


def sample_count(m, samples_per_block=None):
    """Number of observation intervals prescribed by the orbit experiment."""
    case = m["case"]
    if samples_per_block is not None and (
        case not in ("P3", "P4") or not isinstance(samples_per_block, int) or samples_per_block < 1
    ):
        raise ValueError("Positive samples_per_block is only available for P3 and P4")
    if "blocks" in m:
        return (samples_per_block or 16) * m["blocks"]
    if case in ("M2", "M4"):
        return 8 * m["bounces"]
    return 40 if case in ("M3", "T1") else 16


def run(case, *, substeps=None, samples_per_block=None, operator=None, **options):
    """Run one registered orbit. The production closure of ``options`` is used without an operator."""
    m = configuration(case, **options)
    if operator is None:
        operator = production(m)
    else:
        m.update(operator.labels(m["ns"], m["nmu"]))
    samples = sample_count(m, samples_per_block)
    g, p, ix = setup(m, operator)
    pre = operator.coefficients(g, p, limit=substeps is None)
    duration = ot.duration(m)
    shape = np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape)
    direction = m.get("direction", 1)
    ref = ot.exact(m, np.array([0.0]))[0]
    sample = None
    if "blocks" in m:

        def sample(nodes):
            return packet_initial(m, shape, nodes)

        initial = sample(np.arange(m["ns"]) + 0.5)
    else:
        initial = np.zeros(shape, complex)
        initial[0, ..., 0, -1] = ref[:, None] if ref.ndim == 2 else ref
        initial[1] = -initial[0]
    if np.max(abs(initial)) < 1e-10:
        raise ValueError("Initial state unresolved, refine the grid")
    selected = jnp.array(ix)

    def observe(x):
        phi, apar, _ = _compute_fields(x, g, p, pre)
        if "blocks" in m:

            def unfold(a):
                return a[..., -1][..., selected].swapaxes(-2, -1)[..., ::direction].ravel()

            if case == "P4":
                return jnp.concatenate((unfold(x), unfold(phi), unfold(apar)))
            y = unfold(x[0, int(direction > 0), 0])
        else:
            y = x[0, ..., 0, -1].ravel()
        return jnp.concatenate(
            (y, jnp.array([jnp.max(abs(phi)), jnp.max(abs(x[0] + x[1])), jnp.max(abs(x[2]))]))
        )

    initial = jnp.asarray(initial)
    initial_device = initial.device.device_kind
    _, trace, dt, history = integrate(
        operator,
        initial,
        g,
        p,
        pre,
        duration,
        samples,
        0.65,
        observe,
        substeps,
        sample=sample,
        budget_direction=direction if case in ("P3", "P4") else None,
    )
    m.update(
        device=initial_device,
        dt=float(dt),
        substeps=round(duration / samples / dt),
        samples=samples,
        precision="fp64",
    )
    data = {"meta": m, "t": np.linspace(0, duration, samples + 1)}
    if history is not None:
        data["budget"] = history
    if case == "P4":
        z = trace.reshape(samples + 1, -1, *ref.shape)
        data.update(y=z[:, :-2], phi=z[:, -2], apar=z[:, -1])
    else:
        data.update(y=trace[:, :-3].reshape(samples + 1, *ref.shape), leakage=trace[:, -3:].real)
    if sample is not None:
        first = operator.first_sample(m, ref)
        if first is not None:
            data["first_sample"] = first
    if case in ("D2", "P1"):
        data["weights"] = np.asarray(g["intvp"][:, None] * g["intmu"])
    return data
