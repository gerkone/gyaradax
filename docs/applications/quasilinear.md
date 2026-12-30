# Quasilinear fluxes

A nonlinear run gives the turbulent fluxes directly, but it takes hours. A quasilinear model estimates them from a linear run, which takes seconds to minutes. It rests on two observations from nonlinear simulations:

- in many regimes the turbulence keeps the phase relations of the linear modes. The ratio of the flux to the fluctuation intensity of a mode, its *quasilinear weight*, is then close to the linear one.
- the saturated intensity of each $k_y$ can be estimated from linear quantities: the growth rate, the perpendicular wavenumber of the mode and, in the more detailed rules, the shape of the spectrum.

Linear theory gives the weight but not the amplitude, since a linear mode grows without bound. A *saturation rule* supplies the amplitude. Its free constant $C$ is fitted to nonlinear runs.

## What `gyx` computes

{func}`~gyaradax.quasilinear.point_eval.ql_at_point` evaluates the model at one operating point (one set of gradients and geometry):

1. **Linear run.** A linear initial-value run from a small perturbation, in blocks of 100 steps. It stops when the growth rates of all $k_y$ change by less than $10^{-4} + 10^{-3}\max|\gamma|$ between blocks, two blocks in a row, after at least 200 and at most `n_steps_linear` steps. Each $k_y$ is then dominated by its fastest-growing mode. With kinetic electrons the time step is capped at the linear CFL estimate. `df0` starts the run from a given distribution instead of the perturbation, as `ql-gyx` does between transport calls. With `linear_time` the run has a fixed length in $R/v_{th}$ instead ([below](#runs-of-fixed-length)).
2. **Mode quantities.** From the final distribution and potential: the growth rate $\gamma(k_y)$, the linear flux $\Gamma(k_x, k_y)$ of each mode (the same flux integrals as in a nonlinear run) and the potential intensity $|\phi|^2(s, k_x, k_y)$ along the field line.
3. **Weight.** $W(k_y) = \sum_{k_x} \Gamma / \sum_{k_x} |\phi|^2$, the flux per unit intensity, with both sums over the $\theta_0 = 0$ chain (the $k_x$ modes linked to $k_x = 0$, {func}`~gyaradax.quasilinear.rules.kx_chain0`). The mode amplitude cancels, so $W$ does not depend on how far the mode has grown.
4. **Wavenumber.** The mode average $\langle k_\perp^2 \rangle(k_y) = \int \sum_{k_x} k_\perp^2 |\phi|^2\,ds \,/ \int \sum_{k_x} |\phi|^2\,ds$, with $k_\perp^2$ from the metric. It measures how extended the mode is along the field line and radially.
5. **Saturation rule.** The rule turns $\gamma$ and $\langle k_\perp^2\rangle$ into a saturated intensity per $k_y$, multiplies it by $W$ and sums over $k_y$.

`canonical` and `sat0` gate the growth rate with $\hat\gamma = \sigma(20\gamma)\max(\gamma, 0)$, `sat2` with $\hat\gamma = \max(\gamma, 0)$ as in TGLF. Stable modes contribute nothing, and the flux goes smoothly to zero at marginal stability, which keeps its gradient finite. The $k_y = 0$ column is left out.

```python
from gyaradax.quasilinear import calibration, ql_at_point

cal = calibration.load("auto", rule="sat2")
fit = calibration.parameters(cal, "adiabatic")
cn = fit.pop("cn")
qi, qe, pfe = ql_at_point(base, geometry, (24, 8, 16, 9, 8), rule="sat2", cn=cn, rule_options={**cal["options"], **fit})
```

`base` and `geometry` are the small case of {doc}`index`. The grid tuple is $(n_{v_\parallel}, n_\mu, n_s, n_{k_x}, n_{k_y})$. The result is the ion heat flux, the electron heat flux and the electron particle flux, in GKW gyro-Bohm units like the nonlinear diagnostics.

- With adiabatic electrons there is no electron channel: `qe` repeats `qi` and `pfe` is zero.
- With kinetic electrons the three channels share one saturated intensity and one calibration; they differ only in their weight $W$.
- Electromagnetic runs add the magnetic flutter flux of $A_\parallel$ to the weight.

The heat fluxes are clipped to [0, 1000], the particle flux to [-1000, 1000], and fluxes below $10^{-8}$ are set to zero.

### Runs of fixed length

The early stop uses the growth rate over the last few steps, and at two kinds of $k_y$ this rate does not settle. One is a damped $k_y$. The other has two modes, such as an ITG and a TEM, that grow at nearly the same rate: they beat, and the rate over a short window swings between fast growth and decay for hundreds of $R/v_{th}$. The run then goes to its step cap, and the flux depends on the phase of the beat at that step.

`linear_time` instead sets the length of the run in $R/v_{th}$ and measures it over all of it ({func}`~gyaradax.quasilinear.point_eval.linear_fixed_time`). The growth rate of each $k_y$ is the slope of a straight-line fit to $\ln|\phi|$, and the flux and $|\phi|^2$ are averages with that growth taken out. `linear_time` has to cover a few beats. A run from a perturbation first takes `spinup_time`, which is not measured, to let the fastest-growing modes take over. There are no tolerances to set.

## Saturation rules

| rule | flux | idea |
|---|---|---|
| `canonical` | $C \sum_{k_y} W\, \hat\gamma / \langle k_\perp^2\rangle$ | mixing length: a mode saturates when its eddies turn over at its growth rate |
| `sat0` | $C \sum_{k_y} W\, k_y (\hat\gamma / \langle k_\perp^2\rangle)^2$ | Waltz mixing rule: the potential saturates at $\phi \sim \hat\gamma/\langle k_\perp^2\rangle$, the intensity is its square, and $k_y$ comes from the $E\times B$ velocity |
| `sat2` | $C \sum_{k_y} W\, I(k_y)^p\, \Delta k_y$ | TGLF's SAT2 ({doc}`Staebler et al. 2021 <../references>`): zonal-flow mixing couples the modes |

`sat2` first finds $k_{y,\max}$, the peak of $\hat\gamma/k_y$ at ion scales, with $k_y$ in $1/\rho_\mathrm{ref}$. The search window is TGLF's, $0.173\sqrt2\,|\nabla r|_0/\rho_i$ to $0.8\,|\nabla r|_0/\rho_i$. With $\rho_\mathrm{ref} = \sqrt2\rho_i$ this is $0.346$ to $1.131$ times $|\nabla r|_0$, the gradient of the minor radius at the outboard midplane. Above the peak the growth rate is limited by the zonal-flow mixing rate. The intensity is

$$
I(k_y) = \frac{G(k_y)}{k_{y,\max}} \frac{12}{R/L_p}
\left(\frac{\gamma_\mathrm{eff}}{k_{x,\mathrm{width}}\, k_y}\right)^2 ,
$$

with $\gamma_\mathrm{eff}$ the mixing-limited growth rate (zero for stable modes), $R/L_p$ the pressure gradient, $k_{x,\mathrm{width}}$ the radial width of the spectrum and $G$ the geometry factor. The last two change at $k_c = b_0 k_{y,\max}$:

$$
k_{x,\mathrm{width}} = \frac{k_c}{|\nabla r|_0} + b_1 G_q \max(k_y - k_c, 0), \qquad
G = \frac{G_1 \min(k_y, k_c) + G_2 \max(k_y - k_c, 0)}{k_y} ,
$$

$$
G_1 = \frac{1}{|\nabla r|_0} \left(\frac{F}{R_0 B_0}\right)^4 \left\langle \left(\frac{B_0}{B}\right)^4 \right\rangle , \qquad
G_2 = \frac{b_3}{G_q^2} \left\langle \left(\frac{B_0\,|\nabla r|}{B\,|\nabla r|_0}\right)^4 \right\rangle .
$$

$B_0$ is the field at the outboard midplane in units of $B_\mathrm{ref}$, $G_q = B_0/|\nabla r|_0$, $F = R B_t$, $R_0$ the major radius of the flux surface and $\langle\cdot\rangle$ the flux-surface average ({func}`~gyaradax.quasilinear.rules.geom_sat2_factors`). The sum over $k_y$ is an integral, so the constants do not depend on the $k_y$ spacing. $C$ takes the place of SAT2's $b_2$. The constants $b_0$, $b_1$ and $b_3$ default to TGLF's 0.76, 1.22 and 1, and the exponent $p$ (`flux_exponent`) is 1 in SAT2. The rules are plain `jax.numpy` in {mod}`gyaradax.quasilinear.rules`, whose docstrings list every option.

## Calibrations

The amplitude $C$ and the constants of `sat2` set the saturated intensity. They are fitted to nonlinear runs, separately for each electron model, and are the same for every flux channel ($Q_i$, $Q_e$, $\Gamma_e$): the saturated potential does not depend on what it transports. With kinetic electrons `sat2` is SAT2 with its own constants fitted ($C$, $b_0$, $b_1$, $b_3$) and $p = 1$. With adiabatic electrons it keeps TGLF's $b_0$, $b_1$, $b_3$ and fits $C$ and $p$. The fitted values ship with the package:

```python
calibration.names()                                # bundled calibrations
cal = calibration.load("sat2_v5")                  # or "auto" with rule=..., or a JSON path
calibration.parameters(cal, "kinetic")             # {"cn": ..., "b0": ..., "b1": ..., "b3": ...}
calibration.parameters(cal, "adiabatic")           # {"cn": ..., "flux_exponent": ...}
```

A record holds the rule, its `options` and the fitted `parameters` per electron model. A record with parameters per flux channel is rejected. It belongs to the rule, the weights it was fitted with (the $\theta_0 = 0$ chain) and the resolution of the linear runs; refit for another one. With kinetic electrons `sat2_v5` is fitted on 31 kx with `ikxspace` 1, the `kinetic_linear` grid of {doc}`torax`, which has a sixth of the points of the nonlinear grid `kinetic`. Its constants carry over to `kinetic`. `canonical_v4` is fitted on `kinetic` and needs that grid. A fit must call the rule itself: a separate implementation, such as a numpy copy with another gate, gives different constants.

## In TORAX

`ql-gyx` ({doc}`torax`) runs this model at a few radii of a TORAX simulation. The figure is [the iterhybrid example](torax.md#evolved-profiles): `sat2` with kinetic electrons at 8 radii on the `kinetic_linear` grid, against QLKNN and TGLF, each restarted from the QLKNN solution at t = 20 s.

![iterhybrid with ql-gyx, QLKNN and TGLF](figures/torax_iterhybrid_sat2.png)

## Gradients

The rules and the linear run are differentiable. The early stop is a `lax.while_loop`, which reverse mode cannot differentiate, and under `jit` so is a run of `linear_time`. Set `early_stop=False` for a run of exactly `n_steps_linear` steps. `jax.grad` then gives for example the stiffness $\partial Q_i / \partial(R/L_T)$:

```python
def qi_of(rlt):
    p = dataclasses.replace(base, rlt=rlt)
    return ql_at_point(
        p, geometry, (24, 8, 16, 9, 8), rule="sat2", cn=cn, rule_options={**cal["options"], **fit},
        early_stop=False, n_steps_linear=400,
    )[0]

stiffness = jax.grad(qi_of)(6.9)
```

It agrees with a central difference. Reverse mode stores all 400 steps. Forward mode, `jax.jacfwd(qi_of)`, gives the same number without storing them, which allows the longer runs that converge the growth rates.

See {doc}`differentiable` for what can be differentiated and what it costs.

## Limits

- One mode per $k_y$: the run converges to the fastest-growing one, and a subdominant mode with a different weight (a TEM below an ITG, say) is missed.
  {doc}`eigenmodes` finds those.
- Where two modes of a $k_y$ grow at the same rate to within about $10^{-3} v_{th}/R$, their mix takes a thousand $R/v_{th}$ or more to settle. Until then the flux lies between those of the two modes and depends on the start of the run. In `ql-gyx` the time adds up over the calls, since each one continues the last.
- Near marginal stability the growth rates converge slowly, and the run may stop at `n_steps_linear` before they settle.
- Damped $k_y$ have no converged growth rate. Their rate keeps changing, so the early stop, which waits for every $k_y$, does not fire, and the rate at the end of the run enters the rule. In the example above the run goes to the full 2000 steps, and `return_diagnostics=True` reports `gamma_max` = 0.57. That rate belongs to the highest $k_y$, which {doc}`eigenmodes` finds damped. With `linear_time=10.0` and `spinup_time=10.0`, about as many steps, it comes out as -0.13.
- Nonlinear effects without a linear signature, such as the Dimits shift (linearly unstable cases with almost no flux), are outside the model.
- The bundled calibrations are fitted in circular geometry. The rules run on shaped surfaces too, but have not been tested against nonlinear runs there.
