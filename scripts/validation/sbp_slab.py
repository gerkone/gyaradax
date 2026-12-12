"""Exact electromagnetic discrete-velocity waves for the periodic SBP operator.

Run with PYTHONPATH=. python scripts/validation/sbp_slab.py in the project environment.
See docs/numerics/sbp-upwind.md for the two-speed dispersion relation.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.special import i0e, j0, jn_zeros, jv

from gyaradax.backends import create_ops
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import stage_coefficients


def evolve(u, g, p, pre, dt, steps):
    """Run the production RK4 step with no linear chain renormalization."""
    from gyaradax.solver.rk4 import default_state, gkstep_single

    params = replace(p, disable_per_ky_norm=True)
    state = default_state(u.shape[-1])

    def step(_, x):
        return gkstep_single(x, g, params, state, pre, dt_override=dt)[0]

    return jax.lax.fori_loop(0, steps, step, u)


def periodic_geometry(ns, nx, ny, kxmax, kymax, nvpar, nmu, vpmax, ffun):
    """Constant unit metric and reciprocal self-links for every Fourier mode."""
    geom = compute_geometry(
        q=1.0,
        shat=0.0,
        eps=0.1,
        ns=ns,
        nkx=nx,
        nky=ny,
        krhomax=kymax,
        kxmax=kxmax,
        nvpar=nvpar,
        nmu=nmu,
        vpar_max=vpmax,
    )
    links = jnp.broadcast_to(jnp.arange(nx)[:, None], (nx, ny))
    geom.update(
        ixplus=links,
        ixminus=links,
        efun=-jnp.ones(ns),
        bn=jnp.ones(ns),
        ffun=jnp.full(ns, ffun),
        gfun=jnp.zeros(ns),
        dfun=jnp.zeros_like(geom["dfun"]),
        little_g=jnp.tile(jnp.array([1.0, 0.0, 1.0]), (ns, 1)),
    )
    return geom


def slab(ns, *, kx, mass_ratio, sidebands=None):
    """Use the ordinary velocity quadrature with constant geometry and periodic links."""
    nonlinear = sidebands is not None
    width = sidebands if nonlinear else 1
    nx, ny = 2 * width + 1, 2 if nonlinear else 1
    geom = periodic_geometry(ns, nx, ny, kx * width, float(nonlinear), 2, 4, 2.0, 1.0)
    mass = jnp.array([1.0, mass_ratio])
    p = GKParams(
        parallel_closure="sbp_4_2",
        sbp_damping="upwind",
        disp_par=0.0,
        adiabatic_electrons=False,
        nlapar=True,
        nlbpar=False,
        beta=0.01,
        mas=mass,
        vthrat=1 / jnp.sqrt(mass),
        signz=jnp.array([1.0, -1.0]),
        de=jnp.ones(2),
        tmp=jnp.ones(2),
        rlt=jnp.zeros(2),
        rln=jnp.zeros(2),
        drive_scale=0,
        disp_vp=0,
        disp_x=0,
        disp_y=0,
        mixed_precision=False,
        non_linear=nonlinear,
        adaptive_dt=False,
    )
    return geom, p


def characteristics(geom, p):
    """Both signs of both roots. No solver field coefficients or eigensolver."""
    k = float(geom["kxrh"][len(geom["kxrh"]) // 2 + 1])
    mu = np.asarray(geom["mugr"])
    m = np.asarray(p.mas)
    u = 1 / np.sqrt(m)  # v_parallel nodes are +/-1 in each species' own units
    fm = np.exp(-1 - 2 * mu) / np.pi**1.5
    gyro = j0(k * np.sqrt(2 * m[:, None] * mu))
    w = 2 * float(geom["intvp"][0]) * ((gyro**2 * fm) @ np.asarray(geom["intmu"]))
    polar = np.sum(1 - i0e(0.5 * m * k**2))
    amp = p.beta * w * u / (k**2 + 2 * p.beta * (w @ u**2))
    even = np.eye(2) + w[None, :] / polar
    odd = np.eye(2) - 2 * np.outer(u, amp)
    # c^2 e = U O U E e, with g_tau = Z F J0 (e + tau o).
    matrix = (u[:, None] * odd * u) @ even
    (a, b), (d, f) = matrix
    fast2 = (a + f + np.sqrt((a - f) ** 2 + 4 * b * d)) / 2
    slow2 = (a * f - b * d) / fast2
    for root in (slow2, fast2):
        e = np.array([b, root - a])
        e /= np.linalg.norm(e)
        for c in (np.sqrt(root), -np.sqrt(root)):
            o = u * (even @ e) / c
            coef = np.stack((e - o, e + o), axis=1)
            g = (np.asarray(p.signz)[:, None] * fm * gyro)[:, None, :] * coef[..., None]
            yield c, g, w @ e / polar, amp @ o


def check(ns, strength=0.1):
    """Probe the full JAX field and RHS path on a basis of parallel profiles."""
    geom, p = slab(ns, kx=0.3, mass_ratio=0.04)
    pre = stage_coefficients(geom, p)
    ops = create_ops(pre, "jax", mixed_precision=False)
    grid = np.eye(ns)
    norm = np.asarray(pre["sbp"]["norm"]).ravel()
    ds = 1.0 / ns
    np.testing.assert_allclose(norm.sum(), 1, atol=1e-14, rtol=0)
    # Periodic multiplier of L* L / 64, independent of the stencil implementation.
    freq = np.fft.fftfreq(ns)
    symbol = np.sin(np.pi * freq) ** 6
    penalty = np.fft.ifft(symbol[:, None] * np.fft.fft(grid, axis=0), axis=0).real
    penalty /= norm[:, None]

    def probe(profile):
        g = jnp.zeros(pre["phi_weight"].shape, dtype=jnp.complex128)
        g = g.at[..., 2, 0].set(profile)
        phi, apar, _ = ops.compute_fields(g, geom, p, pre)
        f = g_to_f(g, apar, p, pre)

        def rhs(eps):
            return ops.linear_rhs(f, phi, geom, replace(p, disp_par=eps), pre, apar=apar)[..., 2, 0]

        return phi[:, 2, 0], apar[:, 2, 0], rhs(0.0), rhs(strength)

    batch = jax.jit(jax.vmap(probe))
    wave = np.exp(2j * np.pi * np.arange(ns) / ns)
    nyquist = (-1.0) ** np.arange(ns)
    results = []
    for c, g, phi, apar in characteristics(geom, p):
        profiles = g[..., None] * grid[:, None, None, None, :]
        fields, potential, central, total = map(np.asarray, batch(profiles))
        np.testing.assert_allclose(fields, phi * grid, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(potential, apar * grid, atol=2e-12, rtol=2e-12)
        # Rearrange to (output velocity, output s, input s).
        central, total = (np.moveaxis(x, 0, -1).reshape(g.size, ns, ns) for x in (central, total))
        vec = g.reshape(-1)
        project = vec / (vec @ vec)
        adv = np.einsum("i,ijk->jk", project, central)
        predicted = adv - strength * abs(c) * penalty
        scale = abs(c) * np.max(abs(vec)) / ds
        residual = np.max(abs(total - vec[:, None, None] * predicted)) / scale
        np.testing.assert_allclose(central, vec[:, None, None] * adv, atol=2e-11 * scale, rtol=0)
        np.testing.assert_allclose(adv[ns // 2, ns // 2 + 1], -c * (2 / 3) / ds, rtol=2e-11)
        np.testing.assert_allclose(
            norm[:, None] * adv + norm * adv.T.conj(), 0, atol=2e-11 * abs(c)
        )
        assert residual < 2e-11
        # Matrix exponential removes all RK error. The spatial block is not circulant.
        generator = np.einsum("i,ijk->jk", project, total)
        # Initial energy loss per transit is exact even at the nonuniform SBP rows.
        initial_loss = -2 * np.vdot(wave, norm * (generator @ wave)).real / abs(c)
        transit = expm(generator / abs(c)) @ wave
        cutoff = expm(10 * ds * generator / abs(c)) @ nyquist
        results.append(
            dict(
                c=c,
                measured_c=float(-adv[ns // 2, ns // 2 + 1].real * ds * 1.5),
                residual=residual,
                initial_loss=initial_loss,
                transit_error=np.sqrt(norm @ abs(transit - wave) ** 2),
                loss=1 - norm @ abs(transit) ** 2,
                remaining=norm @ abs(cutoff) ** 2,
            )
        )
    return results


def recurrence(ns, strengths=(0.0, 0.1, 0.2), *, sidebands=10, steps=128):
    """Self-consistent travelling wave shearing a charge-neutral perturbation."""
    geom, p = slab(ns, kx=1.0, mass_ratio=1.0, sidebands=sidebands)
    pre = stage_coefficients(geom, p)
    # Equal masses leave the species sum field-free. The fast branch drives the shear.
    c, g, phi, apar = max(characteristics(geom, p), key=lambda mode: mode[0])
    v = -1.0
    period = 1 / (c - v)
    zero = jn_zeros(0, 1)[0]
    ky = float(geom["krho"][1])
    chi = j0(np.sqrt(2 * float(geom["mugr"][0]))) * (phi - 2 * v * apar)
    scale = zero * np.pi * (c - v) / (ky * chi)
    s = np.asarray(geom["sgrid"])
    pump = scale / 2 * g[..., None] * np.exp(2j * np.pi * s)
    initial = np.zeros(pre["phi_weight"].shape, complex)
    initial[..., sidebands + 1, 0] = pump
    initial[..., sidebands - 1, 0] = pump.conj()
    initial[:, 0, 0, :, sidebands, 1] = 1.0
    norm = np.asarray(pre["sbp"]["norm"]).ravel()
    modes = np.arange(-sidebands, sidebands + 1)
    phase = 2 * np.pi * (s - (v + c) * period / 4)
    reference = jv(modes, zero) * np.exp(1j * np.outer(phase, modes))

    # Time-averaged sixth harmonic moment along the exact undamped trajectory.
    moment = zero**2 / 4 + 45 * zero**4 / 64 + 25 * zero**6 / 256
    leading = 2 * abs(v) * period * np.pi**6 * moment / ns**5

    def power(x):
        return norm @ np.sum(abs(x) ** 2, axis=-1)

    def neutral(state):
        pair = np.asarray(state[:, 0, 0, :, :, 1])
        np.testing.assert_allclose(pair[0], pair[1], rtol=0, atol=1e-11)
        return pair.mean(axis=0)

    for strength in strengths:
        q = replace(p, disp_par=jnp.asarray(float(strength)))
        dt = period / (2 * steps)
        mid = evolve(jnp.asarray(initial), geom, q, pre, dt, steps)
        end = evolve(mid, geom, q, pre, dt, steps)
        a, b = neutral(mid), neutral(end)
        yield dict(
            strength=strength,
            half_error=np.sqrt(power(a - reference)),
            half_carrier=norm @ abs(a[:, sidebands]) ** 2,
            returned=norm @ abs(b[:, sidebands]) ** 2,
            loss=1 - power(b),
            leading_loss=strength * leading,
            error=np.sqrt(power(b - initial[0, 0, 0, :, :, 1])),
        )


if __name__ == "__main__":
    enable_x64()
    for n in (18, 36, 72):
        for eps in (0.0, 0.1, 0.2):
            rows = check(n, strength=eps)
            print(
                f"N={n} eps={eps} speeds={rows[0]['c']:.8f},{rows[2]['c']:.8f} "
                f"max_residual={max(r['residual'] for r in rows):.3g} "
                f"initial_loss={rows[2]['initial_loss']:.8g} "
                f"transit_error={rows[2]['transit_error']:.6g} loss={rows[2]['loss']:.6g} "
                f"cutoff_remaining={rows[2]['remaining']:.6g}",
                flush=True,
            )
        for row in recurrence(n):
            print(f"recurrence N={n}", *(f"{k}={v:.8g}" for k, v in row.items()), flush=True)
