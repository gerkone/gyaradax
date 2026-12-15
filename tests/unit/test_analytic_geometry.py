from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.geometry import compute_geometry

_GEOM_KWARGS: dict[str, Any] = dict(
    ns=16,
    nkx=9,
    nky=8,
    nvpar=24,
    nmu=8,
    vpar_max=3.0,
    nperiod=1,
    krhomax=1.4,
)


def _geom_scalar(q_val, shat_val, eps_val, field="bn"):
    """Scalar loss from geometry for AD testing."""
    geom = compute_geometry(
        q=q_val,
        shat=shat_val,
        eps=eps_val,
        kxmax=2.0 * 9 * shat_val,
        **_GEOM_KWARGS,
    )
    return jnp.sum(geom[field] ** 2)


@pytest.mark.parametrize("field", ["bn", "ffun", "gfun", "efun", "little_g"])
def test_geometry_grad_q(field):
    """AD gradient of geometry w.r.t. q matches finite differences."""
    q0, s0, e0 = jnp.array(4.57), jnp.array(3.08), jnp.array(0.19)
    grad_fn = jax.grad(lambda q: _geom_scalar(q, s0, e0, field))
    ad = float(grad_fn(q0))
    eps_fd = 1e-5
    fd = float(
        (_geom_scalar(q0 + eps_fd, s0, e0, field) - _geom_scalar(q0 - eps_fd, s0, e0, field))
        / (2 * eps_fd)
    )
    err = abs(ad - fd)
    rel = err / max(abs(ad), abs(fd), 1.0)
    assert np.isfinite(ad), f"AD gradient is not finite for {field}"
    assert rel < 1e-4, f"AD vs FD mismatch for d({field})/dq: rel={rel:.2e}"


@pytest.mark.parametrize("field", ["bn", "ffun", "gfun", "efun", "little_g"])
def test_geometry_grad_shat(field):
    """AD gradient of geometry w.r.t. shat matches finite differences."""
    q0, s0, e0 = jnp.array(4.57), jnp.array(3.08), jnp.array(0.19)
    grad_fn = jax.grad(lambda s: _geom_scalar(q0, s, e0, field))
    ad = float(grad_fn(s0))
    eps_fd = 1e-5
    fd = float(
        (_geom_scalar(q0, s0 + eps_fd, e0, field) - _geom_scalar(q0, s0 - eps_fd, e0, field))
        / (2 * eps_fd)
    )
    err = abs(ad - fd)
    rel = err / max(abs(ad), abs(fd), 1.0)
    assert np.isfinite(ad), f"AD gradient is not finite for {field}"
    assert rel < 1e-4, f"AD vs FD mismatch for d({field})/dshat: rel={rel:.2e}"


@pytest.mark.parametrize("field", ["bn", "ffun", "gfun", "efun", "little_g"])
def test_geometry_grad_eps(field):
    """AD gradient of geometry w.r.t. eps matches finite differences."""
    q0, s0, e0 = jnp.array(4.57), jnp.array(3.08), jnp.array(0.19)
    grad_fn = jax.grad(lambda e: _geom_scalar(q0, s0, e, field))
    ad = float(grad_fn(e0))
    eps_fd = 1e-5
    fd = float(
        (_geom_scalar(q0, s0, e0 + eps_fd, field) - _geom_scalar(q0, s0, e0 - eps_fd, field))
        / (2 * eps_fd)
    )
    err = abs(ad - fd)
    rel = err / max(abs(ad), abs(fd), 1.0)
    assert np.isfinite(ad), f"AD gradient is not finite for {field}"
    assert rel < 1e-4, f"AD vs FD mismatch for d({field})/deps: rel={rel:.2e}"


def test_geometry_grad_drift_tensors():
    """AD gradients of drift tensors (dfun, hfun, ifun) w.r.t. all params."""
    q0, s0, e0 = jnp.array(4.57), jnp.array(3.08), jnp.array(0.19)
    for field in ["dfun", "hfun", "ifun"]:
        grad_fn = jax.grad(_geom_scalar, argnums=(0, 1, 2))
        dq, ds, de = grad_fn(q0, s0, e0, field)
        assert np.isfinite(float(dq)), f"dq not finite for {field}"
        assert np.isfinite(float(ds)), f"dshat not finite for {field}"
        assert np.isfinite(float(de)), f"deps not finite for {field}"

        # FD check on q only (representative)
        eps_fd = 1e-5
        fd = float(
            (_geom_scalar(q0 + eps_fd, s0, e0, field) - _geom_scalar(q0 - eps_fd, s0, e0, field))
            / (2 * eps_fd)
        )
        rel = abs(float(dq) - fd) / (abs(float(dq)) + 1e-30)
        assert rel < 1e-4, f"AD vs FD mismatch for d({field})/dq: rel={rel:.2e}"


@pytest.mark.verification
@pytest.mark.parametrize("geom_type", ["circ", "s-alpha"])
def test_signj_flips_the_parallel_derivative(geom_type):
    # GKW geom.f90: B^s = signJ / (2 pi q [sqrt(1 - eps^2)]), so F and G change sign with signJ
    from gyaradax.geometry.lapillonne import _circular_geometry

    theta = np.linspace(-np.pi, np.pi, 16, endpoint=False)
    pos, neg = (_circular_geometry(theta, 1.4, 0.8, 0.19, 1.0, s, geom_type) for s in (1.0, -1.0))
    for k in ("ffun", "gfun"):
        np.testing.assert_allclose(np.asarray(neg[k]), -np.asarray(pos[k]), rtol=1e-12)
