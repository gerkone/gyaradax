# Applications

Besides time stepping, `gyx` gives three tools built on the same linear operator, and a TORAX transport model built on them:

- {doc}`eigenmodes`: the dominant and subdominant linear modes, per $k_y$, with an Arnoldi solver.
- {doc}`quasilinear`: turbulent fluxes from one linear solve and a saturation rule.
- {doc}`differentiable`: gradients of anything computed from a run, by JAX automatic differentiation, for sensitivities and inverse problems.
- {doc}`torax`: the `ql-gyx` and `nl-gyx` turbulent transport models for the TORAX transport code.
- {doc}`interop`: inputs, units and integrated outputs of GKW, CGYRO, GENE and GX.

{doc}`production` runs the reference configurations of the test dataset from scratch and compares them with long GKW runs.

The examples on these pages share one small linear case: an ITG mode in circular geometry close to the Cyclone Base Case, on a $(n_{v_\parallel}, n_\mu, n_s, n_{k_x}, n_{k_y})$ = (24, 8, 16, 9, 8) grid. It runs in seconds on a GPU and in about a minute on a CPU.

```python
import dataclasses

import jax
import jax.numpy as jnp
import gyaradax as gyx
from gyaradax import GKParams, compute_geometry, gk_init, gksolve
from gyaradax.operators.precompute import linear_precompute

geometry = compute_geometry(
    q=1.4, shat=0.78, eps=0.19,
    nvpar=24, nmu=8, ns=16, nkx=9, nky=8, krhomax=1.4, kxmax=2 * 9 * 0.78,
)
scalars = ("shat", "q", "eps", "signB", "kxmax", "kymax")
base = GKParams(
    backend="jax", parallel_closure="native",
    rlt=6.9, rln=2.22, dt=0.01, naverage=40, non_linear=False,
    disp_par=0.1, disp_vp=0.1, disp_x=0.1, disp_y=0.1,
    **{k: float(geometry[k]) for k in scalars},
)
```

`import gyaradax` switches JAX to FP64. These examples select JAX and the native stencil so that coefficient preparation and time stepping can run inside JAX transformations.

```{toctree}
:hidden:

eigenmodes
quasilinear
torax
differentiable
production
interop
```
