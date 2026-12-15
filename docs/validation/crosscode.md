# Cross-code comparison

Four Cyclone Base Case variants, each set up once as a gyaradax case and written as the input of GKW, CGYRO, GENE and GX by {doc}`gyaradax.interop <../applications/interop>`, the cross-code translation layer. Every code ran its deck with its own resolution; the outputs were read back with the same package and converted to gyaradax units. In each figure gyaradax is fixed and the tabs switch the comparison code.

The cases are the Cyclone cases of GX's benchmark suite (GX commit 3865a53): $q = 1.4$, $\hat s = 0.8$, $r/a = 0.5$, $R/a = 2.778$ ($\epsilon = 0.18$), $a/L_T = 2.49$, $a/L_n = 0.8$, $T_e = T_i$.

| Case | GX deck | Geometry | Electrons | Run |
|---|---|---|---|---|
| [Linear, Miller](#linear-circular-miller-adiabatic-electrons) | `benchmarks/linear/ITG_cyclone/itg_miller_adiabatic_electrons.in` | circular Miller | adiabatic | linear |
| [Linear, s-alpha](#linear-s-alpha-adiabatic-electrons) | `benchmarks/linear/ITG_cyclone/itg_salpha_adiabatic_electrons.in` | s-alpha | adiabatic | linear |
| [Linear, kinetic](#linear-circular-miller-kinetic-electrons) | `benchmarks/linear/ITG_cyclone/itg_miller_kinetic_electrons.in` | circular Miller | kinetic, $\beta = 10^{-5}$, $A_\parallel$ and $B_\parallel$ | linear |
| [Nonlinear](#nonlinear-circular-miller-adiabatic-electrons) | `benchmarks/nonlinear/cyclone/cyclone_miller_adiabatic_electrons.in` | circular Miller | adiabatic | nonlinear |

All numbers are in gyaradax (GKW) units: lengths in $R$, velocities in $v_{th} = \sqrt{2T/m}$, rates in $v_{th}/R$, wavenumbers as $k_\theta\rho$ at the outboard midplane, heat fluxes in GKW's gyro-Bohm units. CGYRO and GX normalise to the minor radius and $\sqrt{T/m}$, GENE to $R$ and $\sqrt{T/m}$; on this surface a growth rate converts with factor 1.964 from CGYRO and GX and $1/\sqrt2$ from GENE, and $k_\theta\rho$ is 1.209 times CGYRO's and GX's $k_y$ (1.414 in s-alpha). CGYRO's frequency has the opposite sign.

| Code | Version | Build |
|---|---|---|
| gyaradax | master 5a31042 with `gyaradax.interop` | JAX backend on an H100, FP64 (nonlinear: mixed precision) |
| GKW | d3c02d8a (0.4-b1-1250) | CPU, gfortran, Open MPI |
| CGYRO | gacode 1df9cdc | CPU (linear) and GPU (nonlinear), NVHPC |
| GENE | 3.1 (release-3.1, 30fee7166) | CPU (linear) and GPU (nonlinear) |
| GX | 3865a53 | GPU (H100) |

The archived comparison uses the gyaradax revision in the table, which predates the adiabatic-electron and Miller gradient changes. The JSON records the archived numbers plotted and tabulated on this page. Run `python -m workflows.comparisons.crosscode` from the repository root to regenerate the figures.

## How the decks were made

Each GX benchmark deck was read into a `gyaradax.interop` case; the resolution and the run time were set on the case, and every code's deck was written from it:

```python
from dataclasses import replace

from omegaconf import OmegaConf
from gyaradax import interop
from gyaradax.interop import config_from_case

gx, gkw, cgyro, gene = (interop.get(name) for name in ("gx", "gkw", "cgyro", "gene"))
case = gx.read_input("itg_miller_adiabatic_electrons.in")
case = replace(case, nky=7, krhomax=0.725, nkx=1, ns=160, nperiod=3, nvpar=64, nmu=16, vpar_max=4.0, dt=0.005, n_steps=15273)

OmegaConf.save(OmegaConf.create(config_from_case(case)), "gyaradax/config.yaml")
gkw.write_input(case, "gkw/input.dat")
for kt in case.ky:  # one deck per mode for CGYRO and GENE
    one = replace(case, nky=2, krhomax=float(kt))
    cgyro.write_input(one, f"cgyro/{kt:.3f}/input.cgyro", native={"N_THETA": 32, "N_RADIAL": 8, "N_XI": 32, "N_ENERGY": 12, "E_MAX": 8.0})
    gene.write_input(one, f"gene/{kt:.3f}/parameters",
                     native={"box": {"nx0": 9, "nz0": 32, "nv0": 48, "nw0": 16, "lv": 3.0, "lw": 9.0, "nexc": 1},
                             "geometry": {"n_pol": 1}, "general": {"hyp_z": -1, "hyp_v": 0.2}})
gx.write_input(replace(case, nky=16, ns=96, nperiod=2, nvpar=48, nmu=16), "gx/case.in")

gamma_gx = gx.read_output("gx/case.out.nc").to_gkw().gamma  # gyaradax units
```

The physics (geometry, gradients, species, $\beta$, fields) comes from the case; only resolution, dissipation and output keys are given per code through `native`. gyaradax and GKW ran on the same grid. Their reported frequencies use different estimators. The other codes discretise velocity space differently (CGYRO in pitch angle and energy, GENE in $v_\parallel$ and Gauss-Laguerre $\mu$, GX in Hermite-Laguerre moments), and their resolution was chosen per code.

Linear runs put all modes in one run for gyaradax, GKW and GX ($n_{k_x} = 1$, connected along the field line) and one mode per run for CGYRO and GENE. Each code's growth rate and frequency come from its own estimator:

| Code | Growth rate | Frequency |
|---|---|---|
| gyaradax | amplitude ratio over the last output interval (`growth.npz`) | imaginary part of the linear-operator quotient at the final state |
| GKW | amplitude ratio over the last output interval (`growth.dat`) | `frequencies.dat`, last value |
| CGYRO | `out.cgyro.freq`, last value | same |
| GENE | `omega.dat` (GENE's fit at the end of the run) | same |
| GX | `omega_kxkyt`, mean over the second half of the run (GX's test-suite convention) | same |

A point is marked (faded open marker in the figures, `*` in the tables) when its growth rate still varies by more than 2 % of its mean over the last 30 % of the run. GENE's `omega.dat` has no time trace, so its points are not checked.

## Linear, circular Miller, adiabatic electrons

| Code | Resolution | Run time |
|---|---|---|
| gyaradax, GKW | $n_s = 160$ over 5 poloidal turns, $n_{v_\parallel} = 64$, $n_\mu = 16$, $v_\mathrm{max} = 4$, $\Delta t = 0.005$ | $t = 76\,R/v_{th}$ |
| CGYRO | `N_THETA = 32`, `N_RADIAL = 8`, `N_XI = 32`, `N_ENERGY = 12`, `E_MAX = 8` (`N_XI = 48`, `N_ENERGY = 16` at $k_\theta\rho \ge 0.6$) | same |
| GENE | `nz0 = 32` over one poloidal turn (`n_pol = 1`), `nx0 = 9`, `nv0 = 48`, `nw0 = 16`, `lv = 3`, `lw = 9`, `hyp_z = -1`, `hyp_v = 0.2` | same; 200 $R/c_s$ at the lowest $k_y$ |
| GX | `ntheta = 32`, `nperiod = 2`, `nhermite = 48`, `nlaguerre = 16`, `dt = 0.05` | same |

These grids are test grids for this case: fine enough for the linear growth rate, not a production setting of any code.

::::{tab-set}

:::{tab-item} GENE
```{image} ../_static/figs/crosscode/cbc_ad_gene.png
:width: 100%
```
```text
&box   nx0 = 9  nky0 = 1  nz0 = 32  nv0 = 48  nw0 = 16  kymin = 0.3  lv = 3  lw = 9  adapt_lx = .t.  nexc = 1
&general   nonlinear = .f.  timescheme = 'RK4'  calc_dt = .t.  hyp_z = -1  hyp_v = 0.2  init_cond = 'alm'
&geometry  magn_geometry = 'miller'  q0 = 1.4  shat = 0.8  trpeps = 0.18  major_R = 1  minor_r = 0.36  kappa = 1
&species   omn = 2.222224  omt = 6.9166722
```
:::

:::{tab-item} CGYRO
```{image} ../_static/figs/crosscode/cbc_ad_cgyro.png
:width: 100%
```
```text
N_THETA=32  N_RADIAL=8  N_XI=32  N_ENERGY=12  E_MAX=8.0  N_TOROIDAL=1  KY=0.3  NONLINEAR_FLAG=0  DELTA_T=0.01
EQUILIBRIUM_MODEL=2  RMIN=0.5  RMAJ=2.77778  Q=1.4  S=0.8  DLNTDR_1=2.49  DLNNDR_1=0.8  AE_FLAG=1
```
:::

:::{tab-item} GX
```{image} ../_static/figs/crosscode/cbc_ad_gx.png
:width: 100%
```
```text
[Dimensions]  ntheta = 32  nperiod = 2  nky = 16  nkx = 1  nhermite = 48  nlaguerre = 16
[Domain]      y0 = 20.0  jtwist = 3  boundary = "linked"
[Geometry]    geo_option = "miller"  rhoc = 0.5  Rmaj = 2.77778  qinp = 1.4  shat = 0.8
```
:::

:::{tab-item} GKW
```{image} ../_static/figs/crosscode/cbc_ad_gkw.png
:width: 100%
```
```text
&gridsize  nx = 1  n_s_grid = 160  n_mu_grid = 16  n_vpar_grid = 64  nmod = 7  nperiod = 3  vpmax = 4.0  mumax = 8.0
&mode      mode_box = .true.  krhomax = 0.7252  ikxspace = 1
&geom      geom_type = 'miller'  q = 1.4  shat = 0.8  eps = 0.18  kappa = 1.0  gradp_type = 'beta_prime'
```
:::

::::

| $k_\theta\rho$ | gyaradax | GKW | CGYRO | GENE | GX |
|---|---|---|---|---|---|
| 0.121 | 0.0635 (0.114)\* | 0.0635 (0.114)\* | 0.0632 (0.113) | 0.0629 (0.113) | 0.0641 (0.115)\* |
| 0.242 | 0.1666 (0.257) | 0.1666 (0.257) | 0.1654 (0.255) | 0.1655 (0.255) | 0.1667 (0.254) |
| 0.363 | 0.2475 (0.429) | 0.2475 (0.429) | 0.2458 (0.426) | 0.2461 (0.425) | 0.2472 (0.423) |
| 0.483 | 0.2818 (0.611) | 0.2818 (0.611) | 0.2794 (0.608) | 0.2800 (0.606) | 0.2811 (0.602) |
| 0.604 | 0.2689 (0.788) | 0.2689 (0.788) | 0.2670 (0.784) | 0.2666 (0.782) | 0.2679 (0.774) |
| 0.725 | 0.2169 (0.950) | 0.2169 (0.950) | 0.2137 (0.949) | 0.2143 (0.943) | 0.2213 (0.923) |

$\gamma$ ($\omega$) in $v_{th}/R$.

## Linear, s-alpha, adiabatic electrons

| Code | Resolution |
|---|---|
| gyaradax, GKW | as the Miller case |
| GENE | as the Miller case |
| GX | `ntheta = 32`, `nperiod = 2`, `nhermite = 48`, `nlaguerre = 16` |

The CGYRO writer covers Miller geometry only, so CGYRO did not run this case. The s-alpha models of the codes are not identical, and the spread near the stability limit ($k_\theta\rho = 0.71$) reflects that.

::::{tab-set}

:::{tab-item} GENE
```{image} ../_static/figs/crosscode/cbc_sa_gene.png
:width: 100%
```
```text
&geometry  magn_geometry = 's_alpha'  q0 = 1.4  shat = 0.8  trpeps = 0.18  major_R = 1
```
:::

:::{tab-item} CGYRO
Not run: the CGYRO writer covers Miller geometry only.
:::

:::{tab-item} GX
```{image} ../_static/figs/crosscode/cbc_sa_gx.png
:width: 100%
```
```text
[Geometry]  geo_option = "s-alpha"  eps = 0.18  Rmaj = 2.7778  qinp = 1.4  shat = 0.8
```
:::

:::{tab-item} GKW
```{image} ../_static/figs/crosscode/cbc_sa_gkw.png
:width: 100%
```
```text
&geom  geom_type = 's-alpha'  q = 1.4  shat = 0.8  eps = 0.18
```
:::

::::

| $k_\theta\rho$ | gyaradax | GKW | GENE | GX |
|---|---|---|---|---|
| 0.141 | 0.0591 (0.155)\* | 0.0591 (0.155)\* | 0.0580 (0.154) | 0.0598 (0.157)\* |
| 0.283 | 0.1460 (0.353) | 0.1460 (0.353) | 0.1450 (0.351) | 0.1474 (0.349) |
| 0.424 | 0.1818 (0.561) | 0.1818 (0.561) | 0.1810 (0.558) | 0.1827 (0.554) |
| 0.566 | 0.1544 (0.750) | 0.1544 (0.750) | 0.1556 (0.747) | 0.1589 (0.736) |
| 0.707 | 0.0866 (0.893) | 0.0866 (0.893) | 0.0856 (0.902) | 0.1062 (0.896) |

## Linear, circular Miller, kinetic electrons

$m_e/m_i = 2.7 \times 10^{-4}$, $\beta = 10^{-5}$ with $A_\parallel$ and $B_\parallel$, $a/L_{Te} = 2.49$. The following linear test grids were chosen separately for each code:

| Code | Resolution |
|---|---|
| gyaradax, GKW | $n_s = 448$ over 7 poloidal turns (64 per turn), $n_{v_\parallel} = 64$, $n_\mu = 16$, $v_\mathrm{max} = 4$, `disp_par = 0.1`, $\Delta t = 0.00025$, to $t = 20.4\,R/v_{th}$ |
| CGYRO | `N_THETA = 32`, `N_RADIAL = 8`, `N_XI = 48`, `N_ENERGY = 16`, `E_MAX = 8`, `DELTA_T = 0.002`, to $80\,a/c_s$ or its convergence test |
| GENE | `nz0 = 32`, `n_pol = 1`, `nx0 = 5`, `nv0 = 48`, `nw0 = 16`, run to $45\,R/c_s$ |
| GX | `ntheta = 32`, `nperiod = 2`, `nhermite = 48`, `nlaguerre = 16`, to $40\,a/v_t$ (its benchmark deck) |

::::{tab-set}

:::{tab-item} GENE
```{image} ../_static/figs/crosscode/cbc_ke_gene.png
:width: 100%
```
```text
&box      n_spec = 2  nx0 = 5  nky0 = 1  nz0 = 32  nv0 = 48  nw0 = 16  lv = 3  lw = 9
&general  beta = 1e-05  bpar = .t.  hyp_z = -1  hyp_v = 0.2  simtimelim = 45
```
:::

:::{tab-item} CGYRO
```{image} ../_static/figs/crosscode/cbc_ke_cgyro.png
:width: 100%
```
```text
N_THETA=32  N_RADIAL=8  N_XI=48  N_ENERGY=16  E_MAX=8.0  N_FIELD=3  N_SPECIES=2  DELTA_T=0.002  MAX_TIME=80.0
```
:::

:::{tab-item} GX
```{image} ../_static/figs/crosscode/cbc_ke_gx.png
:width: 100%
```
```text
[Dimensions]  ntheta = 32  nperiod = 2  nky = 8  nkx = 1  nhermite = 48  nlaguerre = 16  nspecies = 2
[Domain]      y0 = 10.0  jtwist = 3  boundary = "linked"
```
:::

:::{tab-item} GKW
```{image} ../_static/figs/crosscode/cbc_ke_gkw.png
:width: 100%
```
```text
&gridsize  nx = 1  n_s_grid = 448  n_mu_grid = 16  n_vpar_grid = 64  nmod = 8  nperiod = 4  number_of_species = 2  vpmax = 4.0
&control   dtim = 0.00025  disp_par = 0.1  nlapar = .true.  nlbpar = .true.
```
:::

::::

| $k_\theta\rho$ | gyaradax | GKW | CGYRO | GENE | GX |
|---|---|---|---|---|---|
| 0.121 | 0.135 (0.129)\* | 0.131 (0.143)\* | | | 0.067 (0.163)\* |
| 0.242 | 0.305 (0.259)\* | 0.305 (0.268)\* | 0.298 (0.237) | 0.305 (0.254) | 0.311 (0.257)\* |
| 0.363 | 0.457 (0.461) | 0.457 (0.462) | 0.452 (0.443) | 0.457 (0.451) | 0.452 (0.464)\* |
| 0.483 | 0.517 (0.687) | 0.517 (0.689) | 0.512 (0.678) | 0.517 (0.675) | 0.520 (0.691) |
| 0.604 | 0.496 (0.907)\* | 0.496 (0.917)\* | 0.489 (0.907) | 0.495 (0.894) | 0.499 (0.919)\* |
| 0.725 | 0.394 (1.055)\* | 0.395 (1.268)\* | 0.408 (1.109) | 0.414 (1.089) | 0.425 (1.115)\* |

\* growth rate still moving by more than 2 % over the last 30 % of the run. GX's trace at 0.242 beats between two modes. At $k_\theta\rho = 0.242$–0.604 the archived gyaradax and GKW growth rates agree within 0.03 % and are within 0.1 % of GENE, 2.1 % of GX and 2.3 % of CGYRO. At 0.725 and 0.846 gyaradax and GKW have not settled by $t = 20.4$; the tables and figures omit 0.846. At 0.725 the archived gyaradax final-state estimate gives $\omega = 1.055$ and the final GKW diagnostic gives 1.268. The frequency comparison at this point combines estimator differences with a transient signal.

### Rerun with a reconstructed deck

The reconstructed kinetic Miller deck uses the grid shown above and zero equilibrium pressure gradient. On H200, gyaradax at the archive revision `5a31042` and the stack revision `b3a74dc` gives identical growth rates at every saved time through $t = 20.4$. With the deck fixed, changing the revision leaves the gap to the archived gyaradax rates unchanged. The discrepancy points to differences in the original deck or run setup. The 0.03 % GKW agreement refers to the archived comparison.

Two runs at `b3a74dc` varied only $m_e/m_i$, from $2.7\times10^{-4}$ in the control deck to $2.724486\times10^{-4}$, the interop value. The change in growth rate was below 0.03 % at $k_\theta\rho = 0.242$–0.604, where the 2.3–3.3 % gap to the archive persists. At 0.725 the mass change shifted the final growth rate by 0.045 % and the gap remained 12.4 %. The 0.121 and 0.725 modes were still evolving near the end of the run.

| $k_\theta\rho$ | Archived $\gamma$ | Control $\gamma$ | Higher-mass $\gamma$ | Mass effect vs. control | Higher-mass gap vs. archive |
|---|---:|---:|---:|---:|---:|
| 0.121 | 0.1353 | 0.1181 | 0.1209 | +2.39 % | −10.7 % |
| 0.242 | 0.3049 | 0.3130 | 0.3131 | +0.023 % | +2.7 % |
| 0.363 | 0.4566 | 0.4667 | 0.4669 | +0.025 % | +2.3 % |
| 0.483 | 0.5170 | 0.5300 | 0.5301 | +0.014 % | +2.5 % |
| 0.604 | 0.4955 | 0.5118 | 0.5118 | −0.00031 % | +3.3 % |
| 0.725 | 0.3938 | 0.4426 | 0.4424 | −0.045 % | +12.4 % |

At 0.725 the control rerun gives $\omega = 1.122$ from the final-state operator quotient and 1.161 from the change in phase between $t = 20.4$ and 20.5. The latter follows GKW's [`calc_phase`](https://bitbucket.org/gkw/gkw/src/d3c02d8a134708d509879bd6b138133ddece8d77/src/diagnos_growth_freq.f90#lines-734) routine, which sums all regular fields over the radial and parallel grid for each mode and takes the phase of that sum. The archived frequency difference also includes the transient signal at this wavenumber. The rerun values and revision IDs are in `workflows/comparisons/crosscode_results.json`.

```bash
gyaradax run workflows/comparisons/cyclone_kinetic_miller.yaml --block-size 4000 --from-scratch
```

This command runs the control deck. For the electron-mass check, copy the YAML, change `physics.mas` to `[1, 0.0002724486]`, and use a separate output directory. Both reruns report growth over the last diagnostic window ending at $t = 20.4$.

The kinetic-electron runs resolve electron streaming with a finite-difference derivative along $s$ in gyaradax and GKW. The parallel grid and the fourth-order numerical dissipation (`disp_par`) both affect the growth rate. The listed parameters apply to the archived comparison grid and the reconstructed rerun deck.

## Nonlinear, circular Miller, adiabatic electrons

The box of GX's nonlinear Cyclone deck: 192 x 64 real-space points in GX, which are 127 x 22 de-aliased modes, $k_\theta\rho = 0.043$ to 0.90, `ikxspace = 5` (GX `jtwist = 5`), one poloidal turn, 24 points along the field line. GX runs its benchmark deck unchanged; the other decks are written from the case read from it, so the box is the same in every deck, and the velocity grid, dissipation and time step are each code's own. GX's resolution is the one its paper marks as converged in velocity space. The gyaradax (and GKW) grid has gyaradax's production velocity grid in GX's box; it is a test grid, not one of gyaradax's production grids (85 x 32 modes to $k_\theta\rho = 1.4$, $n_s = 16$). Every code starts from its own small random perturbation (gyaradax and GKW `finit = noise`, GENE `init_cond = 'ppj'`, CGYRO `AMP`, GX `init_amp`) and runs to at least $t = 204\,R/v_{th}$ ($400\,a/v_t$, GX's `t_max`).

$Q_i$ is averaged over the last 30 % of GX's run, $t = 142.6$ to $203.6\,R/v_{th}$, in every code. The $\pm$ is the standard deviation of the trace over that window; the two halves of the window are listed to check that the flux has stopped growing. The window is short for turbulence statistics (GX's paper runs this resolution to $t = 1000\,a/v_t$ and gives $7.2 \pm 0.8$ in GX units, 19.6 in gyaradax units, with A100 GPUs and single precision).

| Code | Grid | Dissipation | Time step | Hardware |
|---|---|---|---|---|
| gyaradax | 127 x 22 modes, $n_s = 24$, $n_{v_\parallel} = 32$, $n_\mu = 8$, $v_\mathrm{max} = 3$ (test grid) | `disp_par = 1`, `disp_vp = 0.2`, `disp_x = disp_y = 0.1` | 0.01, adaptive (not reduced) | H100, JAX, mixed precision |
| gyaradax, finer grid | as above with $n_s = 32$, $n_{v_\parallel} = 48$, $n_\mu = 12$ (test grid) | same | same | H100 NVL, JAX, mixed precision |
| GKW | same deck as gyaradax | same | 0.01 | CPU, 64 ranks on a shared node |
| GENE | `nx0 = 128`, `nky0 = 22`, `nz0 = 24`, `nv0 = 32`, `nw0 = 8`, `lv = 3`, `lw = 9` | `hyp_z = -1`, `hyp_v = 0.2` | 0.0076 $R/c_s$ (GENE's estimate, set by `hyp_z`) | H100 NVL |
| CGYRO | `N_RADIAL = 128`, `N_TOROIDAL = 22`, `N_THETA = 24`, `N_XI = 24`, `N_ENERGY = 12`, `E_MAX = 9` | CGYRO defaults | `DELTA_T = 0.01` $a/c_s$ | H100 NVL |
| GX | `nx = 192`, `ny = 64`, `ntheta = 24`, `nhermite = 8`, `nlaguerre = 4` | hypercollisions, `D_hyper = 0.05` | RK3, `cfl = 0.9` | H100 |


::::{tab-set}

:::{tab-item} GENE
```{image} ../_static/figs/crosscode/cbc_nl_gene.png
:width: 100%
```
```text
&box       nx0 = 128  nky0 = 22  nz0 = 24  nv0 = 32  nw0 = 8  kymin = 0.03546  lv = 3  lw = 9  adapt_lx = .t.  nexc = 5
&general   nonlinear = .t.  timescheme = 'RK4'  calc_dt = .t.  hyp_z = -1  hyp_v = 0.2  init_cond = 'ppj'  simtimelim = 148.5
&geometry  magn_geometry = 'miller'  q0 = 1.4  shat = 0.8  trpeps = 0.18  major_R = 1  minor_r = 0.36  kappa = 1
```
:::

:::{tab-item} CGYRO
```{image} ../_static/figs/crosscode/cbc_nl_cgyro.png
:width: 100%
```
```text
N_RADIAL=128  BOX_SIZE=5  N_TOROIDAL=22  KY=0.03546  N_THETA=24  N_XI=24  N_ENERGY=12  E_MAX=9.0
NONLINEAR_FLAG=1  DELTA_T=0.01  MAX_TIME=412.5  AMP=0.001  AE_FLAG=1
```
:::

:::{tab-item} GX
```{image} ../_static/figs/crosscode/cbc_nl_gx.png
:width: 100%
```
```text
[Dimensions]  ntheta = 24  nperiod = 1  ny = 64  nx = 192  nhermite = 8  nlaguerre = 4
[Domain]      y0 = 28.2  boundary = "linked"
[Time]        t_max = 400.0  cfl = 0.9  scheme = "rk3"
[Dissipation] hypercollisions = true  hyper = true  D_hyper = 0.05  p_hyper = 2
```
:::

:::{tab-item} GKW
```{image} ../_static/figs/crosscode/cbc_nl_gkw.png
:width: 100%
```
```text
&control   non_linear = .true.  dtim = 0.01  naverage = 40  disp_par = 1.0  disp_vp = 0.2  disp_x = 0.1  disp_y = 0.1
&gridsize  nx = 127  n_s_grid = 24  n_mu_grid = 8  n_vpar_grid = 32  nmod = 22  nperiod = 1  vpmax = 3.0  mumax = 4.5
&mode      mode_box = .true.  krhomax = 0.9001  ikxspace = 5
&spcgeneral  finit = 'noise'  amp_init = 0.001
```
:::

::::

Ion heat flux in gyaradax units, mean $\pm$ standard deviation of the trace:

| Code | $t = 142.6$-$203.6$ | halves of the window | $t = 60$-$203.6$ |
|---|---|---|---|
| gyaradax | 17.3 $\pm$ 2.8 | 18.1, 16.6 | 17.2 $\pm$ 2.6 |
| gyaradax, finer grid | 15.6 $\pm$ 2.3 | 14.0, 17.3 | 16.7 $\pm$ 2.7 |
| GKW | 19.8 $\pm$ 3.6 | 20.4, 19.2 | 18.3 $\pm$ 2.9 |
| GENE | 16.9 $\pm$ 1.3 | 16.4, 17.4 | 17.3 $\pm$ 1.4 |
| CGYRO | 13.4 $\pm$ 0.8 | 13.7, 13.2 | 14.6 $\pm$ 1.7 |
| GX | 17.7 $\pm$ 1.6 | 17.5, 18.0 | 18.0 $\pm$ 1.8 |

The gyaradax and GKW decks are identical; their traces separate after the initial burst at $t \approx 30$. In GX units, GX's 17.7 is $6.5 \pm 0.6$.
