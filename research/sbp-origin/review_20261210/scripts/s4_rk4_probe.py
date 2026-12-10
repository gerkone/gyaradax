"""Scalar and small-matrix checks of the filtered Gaussian probe RK4 cap (solver/filtered_probe.py)."""
import sys, math
import numpy as np
sys.path.insert(0, sys.argv[1])
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from gyaradax.solver import filtered_probe as fp

R = fp._rk4
# 1. imaginary-axis identity and limit
y = np.linspace(0, 4, 4001)
print("1) |R(iy)|^2 identity err", np.abs(np.abs(R(1j * y))**2 - (1 + y**6 * (y**2 - 8) / 576)).max(), " limit", math.sqrt(8))

# 2. first exit along left-half-plane rays, brute force
th = np.linspace(np.pi / 2, np.pi, 2001)
rad = np.linspace(5e-4, 6, 12000)
Z = rad[None, :] * np.exp(1j * th)[:, None]
inside = np.abs(R(Z)) <= 1 + 1e-15
first_exit = rad[np.argmin(inside, axis=1)]
print("2) first exit over LHP rays: min %.5f at angle %.4f rad, max %.5f" % (first_exit.min(), th[first_exit.argmin()], first_exit.max()))
code_r = fp._ray_radius(np.exp(1j * th))
print("   code _ray_radius vs brute force: max abs diff %.2e (grid step 5e-4)" % np.abs(code_r - first_exit).max())
reenter = [(inside[i, np.argmin(inside[i]):]).any() for i in range(0, len(th), 5)]
print("   rays that re-enter after first exit (not star-shaped):", int(np.sum(reenter)), "of", len(reenter))

# 3. safe_scale against brute force on a fine polar grid
def brute(level):
    g = np.abs(Z * R(Z))
    ok = g <= level
    outer = np.where(ok.any(1), rad[ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)], np.nan)
    return np.nanmin(first_exit / outer)
for level in (0.5, 1.0, 2.0, 2.7, 2.83, 3.0, 4.0, 10.0):
    print("3) level %5.2f safe_scale %.6f brute %.6f" % (level, fp.safe_scale(level), brute(level)))

# 4. matrices: returned cap against the true first modal crossing
def true_cap(L):
    lam = np.linalg.eigvals(L)
    lam = lam[(lam.real <= 0) & (np.abs(lam) > 1e-12)]
    return np.min(fp._ray_radius(lam / np.abs(lam)) / np.abs(lam))

def cap(L, seed=0, delta=1e-16):
    Lj = jnp.asarray(L)
    return float(fp.block_stability_limit(lambda v: Lj @ v, (L.shape[0],), jax.random.key(seed), delta=delta))

rng = np.random.default_rng(1)
n = 200
cases = {}
cases["skew (streaming-like)"] = (lambda: (lambda A: A - A.T)(rng.normal(size=(n, n))))()
A = rng.normal(size=(n, n)); S = A - A.T; D = np.diag(rng.uniform(0, 1, n)) * np.abs(np.linalg.eigvals(S)).max() * 0.3
cases["skew + damping"] = S - D
cases["skew + damping + growing drive"] = S - D + 0.05 * np.abs(np.linalg.eigvals(S)).max() * np.eye(n) * (rng.uniform(size=n) < 0.05)
J = np.diag(np.full(n, -1.0)) + 1e3 * np.diag(np.ones(n - 1), 1)
cases["Jordan-like (lambda=-1, coupling 1e3)"] = J
# nonnormal advection: upwind first-order chain
U = (-np.eye(n) + np.diag(np.ones(n - 1), -1)) * n
cases["upwind advection (nonnormal)"] = U
for name, L in cases.items():
    L = L.astype(complex)
    h, ht = cap(L), true_cap(L)
    seeds = [cap(L, s) for s in range(1, 6)]
    rho = np.abs(np.linalg.eigvals(L)).max()
    # one-step 2-norm amplification at the returned cap
    Rm = np.eye(n) + sum(np.linalg.matrix_power(h * L, k) / math.factorial(k) for k in range(1, 5))
    sv = np.linalg.svd(Rm, compute_uv=False)[0]
    pw = max(np.linalg.norm(np.linalg.matrix_power(Rm, k), 2) for k in (1, 2, 5, 10, 20, 50, 100, 200))
    print("4) %-38s cap %.4e true crossing %.4e ratio %.3f  halfdisk-only ratio %.3f  seeds spread %.3f%%  ||R(hL)|| %.3g  max_k||R^k|| %.3g"
          % (name, h, ht, h / ht, 2.6155 / rho / ht, 100 * (max(seeds) - min(seeds)) / h, sv, pw))

# 5. cost of the fixed margin
for delta, m in ((1e-16, 256), (1e-6, 256), (1e-16, 1024)):
    eps = math.sqrt(-math.log1p(-0.5 * delta))
    print("5) delta %.0e powers %d: built-in radius inflation %.4f" % (delta, m, eps ** (-1 / m)))
