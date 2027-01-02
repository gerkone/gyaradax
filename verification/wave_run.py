"""Initial-value measurements of slab waves."""

from dataclasses import asdict, replace

import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import GKParams
from gyaradax.operators.fields import _compute_fields, g_to_f
from verification.sbp_slab import periodic_geometry, recurrence_launch, slab
from verification.wave_theory import COLLISION_MODES, model

# drives of the marginal scan relative to the critical K4 gradient
THRESHOLD_DRIVES = (0.9, 0.97, 1.0, 1.03, 1.1)


def inputs(operator, point, grid, *, ffun=1 / (2 * np.pi), shear=0.0):
    """Construct the geometry and the parameters of a wave for one operator."""
    nonlinear = point.case == "N1"
    nx, ny = (5, 3) if nonlinear else (1, 1)
    g = periodic_geometry(
        grid["ns"],
        nx,
        ny,
        2 * point.k if nonlinear else 0.0,
        (2 if nonlinear else 1) * point.k,
        grid["nvpar"],
        grid["nmu"],
        grid["vpmax"],
        ffun,
    )
    # The circular geometry builder converts k_theta to ky before we set the unit metric.
    g["krho"] = jnp.arange(ny) * point.k if nonlinear else jnp.array([point.k])
    g["kymax"] = g["krho"][-1]
    if shear:
        tilt = 2 * np.pi * shear * g["sgrid"]
        g["little_g"] = jnp.stack((1 + tilt**2, tilt, jnp.ones_like(tilt)), axis=1)
    g["kthnorm"] = jnp.array(1.0)
    if not nonlinear:
        g["efun"] = jnp.ones_like(g["efun"])
    g["dfun"] = g["dfun"].at[:, 1].set(point.drift)
    species = jnp.asarray(point.species)
    m, z, t, n, rn, rt = species[0] if point.adiabatic else species.T
    p = GKParams(
        backend="jax",
        **operator.parameters,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        mixed_precision=False,
        non_linear=nonlinear,
        disable_per_ky_norm=True,
        mas=m,
        signz=z,
        tmp=t,
        de=n,
        rln=rn,
        rlt=rt,
        vthrat=jnp.sqrt(t / m),
        adiabatic_electrons=bool(point.adiabatic),
        tmp_e=1 / point.adiabatic if point.adiabatic else None,
        nlapar=bool(point.beta),
        nlbpar="bpar" in point.fields,
        beta=point.beta,
        collisions=point.case == "C2" and point.nu > 0,
        coll_freq_override=True,
        coll_freq=point.nu,
        coll_en_scatter=False,
        coll_friction=False,
    )
    return operator.geometry(g), p


def setup(operator, point, grid, substeps):
    g, p = inputs(operator, point, grid)
    return g, p, operator.coefficients(g, p, limit=substeps is None)


def stable_substeps(interval, safety, limit):
    if not np.isfinite(limit) or limit <= 0 or not 0 < safety <= 1:
        raise ValueError("Invalid timestep limit or safety factor")
    return max(1, int(np.ceil(interval / (safety * limit))))


def integrate(
    operator,
    initial,
    g,
    p,
    pre,
    duration,
    samples,
    safety,
    observe,
    substeps,
    *,
    sample=None,
    budget_direction=None,
):
    """Advance with the given substeps, or the largest stable step if they are None."""
    dt_sample = duration / samples
    nsub = substeps
    if nsub is None:
        nsub = stable_substeps(dt_sample, safety, float(pre.linear_dt_limit))
    elif not isinstance(nsub, int) or nsub < 1:
        raise ValueError("Expected positive integer substeps")
    return operator.evolve(
        initial,
        g,
        p,
        pre,
        duration,
        samples,
        observe,
        nsub,
        sample=sample,
        budget_direction=budget_direction,
    )


def window(point, grid):
    """Fit windows in R_ref/v_th,ref, chosen before seeing the signal."""
    me, _, te = point.species[-1][:3]
    speed = max(np.sqrt(t / m) for m, _, t, *_ in point.species)
    rec = 2 * np.pi * grid["nvpar"] / (2 * grid["vpmax"] * speed)
    start, end = 2.0, 10.0
    if point.case in ("E1", "E3"):
        start, end = np.array([3.0, 15.0]) * np.sqrt(point.beta + me * point.k**2)
    elif point.case == "E2":
        start, end = (2.0, 9.0) if point.beta < 1 else (2.0, max(10.0, point.beta))
    elif point.case == "E4":
        start, end = np.array([4.0, 40.0]) * np.sqrt(me) * point.k
    elif point.case == "K4":
        start, end = 5.0, 30.0
    elif point.case in ("K5", "K7"):
        start, end = 2.0, 8.0
    elif point.case == "K6":
        start, end = np.array([4.0, 24.0]) * np.sqrt(me / te)
    elif point.case == "C2":
        start, end = 0.0, 8.0
    if not point.drift and end > 0.85 * rec:
        raise ValueError(
            f"Increase nvpar to at least {int(np.ceil(grid['nvpar'] * end / (0.85 * rec)))} before velocity recurrence"
        )
    return start, end, None if point.drift else rec


def sample_count(point, end):
    """Number of observation intervals required for the selected wave."""
    samples = 240
    if point.case in ("K2", "K3"):
        # The fast electrostatic branch shares this trace with the acoustic
        # poles. Sample above its Nyquist rate also at physical electron mass.
        fast = np.sqrt(sum(z**2 * n / m for m, z, _, n, *_ in point.species)) / point.k
        samples = max(samples, int(np.ceil(end * fast / 2)))
    return samples


def run(operator, point, grid, safety=0.75, *, substeps=None):
    start, end, rec = window(point, grid)
    g, p, pre = setup(operator, point, grid, substeps)
    vp = g["vpgr"][:, None]
    y = 2 * g["mugr"][None, :]
    fm = jnp.exp(-(vp**2) - y) / np.pi**1.5
    mode = jnp.exp(2j * np.pi * g["sgrid"] * (not point.drift))
    proj = mode.conj() * jnp.ravel(pre.sbp.norm)
    weights = g["intvp"][:, None] * g["intmu"][None, :]
    basis = jnp.stack(jnp.broadcast_arrays(1.0, vp, 2 * vp**2 - 1, y - 1))
    gyro = pre.species.bessel[..., 0, 0, 0].reshape(len(point.species), -1, grid["nmu"])
    initial = jnp.zeros((len(point.species), *fm.shape), dtype=complex)
    if point.case in ("E1", "E3", "E4"):
        initial = initial.at[-1].set(vp * fm)
    elif point.case == "E2":
        initial = initial.at[0].set((y - 1) * fm if point.beta >= 1 else vp * fm)
    elif point.case == "K6":
        initial = initial.at[-1].set(fm)
    else:
        initial = initial.at[:].set(fm)
    if point.adiabatic:
        initial = initial[0]
    initial = (initial[..., None] * mode)[..., None, None]

    def project(u):
        fields = _compute_fields(u, g, p, pre)
        f = g_to_f(u, fields[1], p, pre)
        coeff = (f[..., 0, 0] @ proj).reshape(len(point.species), *fm.shape)
        return fields, coeff

    def observe(u):
        fields, coeff = project(u)
        amps = jnp.stack([field[:, 0, 0] @ proj for field in fields if field is not None])
        moments = jnp.einsum("avm,bvm->ab", coeff * gyro * weights, basis)
        return jnp.concatenate((amps, moments.ravel()))

    samples = sample_count(point, end)
    final, trace, dt, _ = integrate(
        operator, initial, g, p, pre, end, samples, safety, observe, substeps
    )
    meta = dict(
        code="gyaradax",
        model=asdict(point),
        grid=grid,
        dt=dt,
        linear_dt_limit=float(pre.linear_dt_limit) if substeps is None else None,
        fit_start=float(start),
        t_rec=rec,
        **operator.labels(grid["ns"], grid["nmu"]),
        channels=point.channels,
        precision="fp64",
    )
    return dict(
        meta=meta,
        t=np.linspace(0, end, samples + 1),
        signals=trace,
        final_f=np.asarray(project(final)[1]),
        vp=np.ravel(vp),
        yperp=np.ravel(y),
        weights=np.asarray(weights),
    )


def collide(operator, point, grid, safety, amplitude, *, substeps=None):
    """Two perpendicular counterpropagating shear waves, at two drive amplitudes."""
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("N1 requires positive finite amplitude")
    g, p, pre = setup(operator, point, grid, substeps)
    va = 1 / np.sqrt(point.beta)
    period = 2 * np.pi / va
    vp = g["vpgr"][:, None]
    fm = jnp.exp(-(vp**2) - 2 * g["mugr"][None, :]) / np.pi**1.5
    # Lift prescribed phi and psi into the discrete density and current moments.
    density = (
        jnp.zeros(np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape), complex)
        .at[0, :, :, :, 3, 0]
        .set(fm[..., None])
    )
    current = jnp.zeros_like(density).at[1, :, :, :, 3, 0].set((vp * fm)[..., None])
    even = fm / _compute_fields(density, g, p, pre)[0][0, 3, 0]
    odd = vp * fm / (2 * va * _compute_fields(current, g, p, pre)[1][0, 3, 0])
    wave = jnp.exp(2j * np.pi * g["sgrid"])
    u = jnp.zeros_like(density)
    for ix, iy, sign in ((3, 0, -1), (2, 1, 1)):
        pump = jnp.stack([even, sign * odd])[..., None] * wave**sign
        u = u.at[..., ix, iy].set(pump)
        if iy == 0:
            u = u.at[..., 1, 0].set(pump.conj())
    norm = jnp.ravel(pre.sbp.norm)

    def observe(state):
        phi, apar, _ = _compute_fields(state, g, p, pre)
        fields = jnp.stack([phi, 2 * va * apar], axis=-1)
        return jnp.stack(
            [(norm * wave ** (-z)) @ fields[:, 2 + x, y] for x, y, z in COLLISION_MODES]
        )

    traces = []
    for scale in (amplitude, amplitude / 2):
        _, signal, dt, _ = integrate(
            operator, scale * u, g, p, pre, period, 32, safety, observe, substeps
        )
        traces.append(signal)
    meta = dict(
        code="gyaradax",
        model=asdict(point),
        grid=grid,
        dt=dt,
        linear_dt_limit=float(pre.linear_dt_limit) if substeps is None else None,
        modes=COLLISION_MODES,
        amplitude=amplitude,
        **operator.labels(grid["ns"], grid["nmu"]),
        precision="fp64",
    )
    return dict(meta=meta, t=np.linspace(0, period, 33), signals=np.stack(traces))


def shear(operator, grid, safety=0.75, *, substeps=None, sidebands=10):
    """Shear a charge-neutral perturbation by a travelling wave until it returns to its launch."""
    g, p = slab(grid["ns"], kx=1.0, mass_ratio=1.0, sidebands=sidebands)
    g, p = operator.geometry(g), replace(p, **operator.parameters)
    pre = operator.coefficients(g, p, limit=substeps is None)
    initial, period, exact = recurrence_launch(g, p)

    def observe(state):
        return state[:, 0, 0, :, :, 1]

    _, trace, dt, _ = integrate(
        operator, jnp.asarray(initial), g, p, pre, period, 2, safety, observe, substeps
    )
    meta = dict(
        code="gyaradax",
        grid=grid,
        dt=dt,
        sidebands=sidebands,
        **operator.labels(grid["ns"], len(g["mugr"])),
        precision="fp64",
    )
    t = period * np.arange(3) / 2
    return dict(
        meta=meta,
        t=t,
        y=trace,
        ref=np.stack([exact(x) for x in t]),
        norm=operator.chain(grid["ns"]).norm,
    )


def experiment(operator, case, grid, *, substeps=None, threshold=False, amplitude=None, **physics):
    """Run one registered wave, the N1 collision or the K4 scan across marginal stability."""
    if amplitude is not None and case != "N1":
        raise ValueError("The amplitude applies only to N1")
    if not threshold:
        point = model(case, **physics)
        if case == "N1":
            amplitude = 8.0 if amplitude is None else amplitude
            return collide(operator, point, grid, 0.75, amplitude, substeps=substeps)
        return run(operator, point, grid, substeps=substeps)
    if case != "K4" or "drive" in physics:
        raise ValueError("The threshold scan selects the K4 drives")
    traces = [
        run(operator, model("K4", drive=drive, **physics), grid, substeps=substeps)
        for drive in THRESHOLD_DRIVES
    ]
    data = dict(traces[2], meta=dict(traces[2]["meta"], scan=[d["meta"] for d in traces]))
    for key in ("signals", "final_f"):
        data[key] = np.stack([d[key] for d in traces])
    return data
