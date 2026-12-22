# Configuration

A run config is a YAML file with the sections below, in this order. Names follow GKW's `input.dat` where there is an equivalent; `gyaradax convert` writes a complete config from a GKW run directory. Every key maps to a field of
{class}`~gyaradax.core.params.GKParams` or of the geometry, whose docstrings give the full list and defaults.

```yaml
run:
  name: itg_high_shear
  data_dir: null           # GKW run directory: geometry from its geom.dat, resume from its K-files
solver:
  dt: 0.01                 # time stepping
  n_steps: 400
  naverage: 40             # steps per normalisation / growth-rate window
  dump_interval: 3         # checkpoint every dump_interval x naverage steps
  non_linear: true
  adaptive_dt: false       # CFL-adaptive dt (nonlinear runs)
  finit: cosine2           # initial condition
  amp_init: 1.0e-4
  parallel_closure: sbp_4_2_linked
  sbp_damping: curvature   # volume damping on nonzero SBP modes
  sbp_origin: constrained  # Fourier origin evolution
  sbp_disp: 0.1            # dissipation
  disp_vp: 0.2
  disp_x: 0.1
  disp_y: 0.1
  nlapar: false            # electromagnetic fields
  nlbpar: false
  backend: cuda            # backend and kernels
  mixed_precision: true
  fused_bracket: false     # explicit packing for the CUDA bracket
physics:
  rlt: 10.17               # one value per species for kinetic runs
  rln: 2.61
  mas: 1.0
  tmp: 1.0
  de: 1.0
  signz: 1.0
geometry:
  geometry_model: circ     # circ, s-alpha or miller
  q: 4.57
  shat: 3.08
  eps: 0.19
grid:
  nvpar: 32
  nmu: 8
  ns: 16
  nkx: 85
  nky: 32
  adiabatic_electrons: true
  vpar_max: 3.0
  nperiod: 1
  krhomax: 1.4
  ikxspace: 5
# optional sections
# collisions:
#   freq_override: true
#   freq: 0.01
# sharding:
#   n_gpus: 4
# debug:
#   telemetry: true
```

`solver.sbp_origin` accepts `constrained` (default with SBP) and `frozen`. The constrained origin requires an SBP closure. Unsupported combinations stop with an error. Set `frozen` explicitly to run them without evolving the origin. Electrostatic kinetic runs require odd `grid.ns` when the grid contains the Fourier origin. The reported kinetic electrostatic potential has zero flux-surface average. Electromagnetic runs require kinetic electrons and `nlapar: true`, allow either parity, and support optional `nlbpar: true` for local pressure balance. Adiabatic electrons support electrostatic fields and either parity. It evolves the charge-neutral Fourier origin on a symmetric, cell-centred parallel velocity grid. Origin collisions require a uniform cell-centred perpendicular speed grid and use the full linearized Landau operator with closed velocity boundaries.

The Landau operator matches evolved species to collision backgrounds by mass, charge, temperature and density. Additional backgrounds have fixed Maxwellians with zero perturbation. Fixed-only backgrounds act on each target independently. A list that includes evolved backgrounds must include all evolved species for reciprocal pair collisions.

## `run`

| Key | Default | Meaning |
|---|---|---|
| `name` | | names the output directory `outputs_<adiabatic or kinetic>_<name>` |
| `data_dir` | none | GKW run directory: geometry from its `geom.dat`, resume from its K-files |
| `block_size` | `dump_interval * naverage` | steps per block. Diagnostics are written every block |
| `snapshot_every` | 1 | write the restart snapshot every this many blocks |
| `save_dumps` | false | keep every snapshot instead of only the latest |

The command-line flags of the same names (`--block-size`, `--snapshot-every`, `--save-dumps`) override them.

## `solver`

### Time stepping

| Key | Default | Meaning |
|---|---|---|
| `dt` | 0.01 | upper bound on the timestep in fixed and adaptive runs |
| `n_steps` | | total steps of the run |
| `naverage` | 40 | steps per normalisation and growth-rate window |
| `disable_per_ky_norm` | false | keep linear amplitudes unscaled while still recording growth rates every `naverage` steps |
| `dump_interval` | | blocks are `dump_interval * naverage` steps long |
| `non_linear` | false | include the ExB nonlinearity |
| `adaptive_dt` | false | adapt dt to the CFL limit every step (nonlinear runs) |
| `fac_dtim_est` | 0.95 | fraction of the estimated linear RK4 stability crossing |
| `fac_dtim_nl` | 0.95 | safety factor of the nonlinear CFL estimate |

### Parallel closure

The default is `parallel_closure: sbp_4_2_linked` with `sbp_damping: curvature`. It requires at least eight parallel cells per block. Select `parallel_closure: native` for the GKW stencil, conservative dissipation projections or double-single linear arithmetic. Linked SBP supports species and magnetic moment splits with `backend: cuda` and `linear_arith: fp64`. Each GPU must retain at least as many magnetic moment points as the rank of the open-face basis. The CUDA backend always fuses the SBP volume update with RK4 and the outgoing velocity moments. The nonlinear bracket uses the usual precision setting. Use `backend: jax` for differentiation or to split SBP over species, parallel velocity and magnetic moment with `n_gpus_sp`, `n_gpus_vp` and `n_gpus_mu`.

For [characteristic upwinding](../numerics/sbp-upwind.md), set the following solver keys. The example uses the [optimized skew links](../numerics/index.md#sbp-linked-interfaces). Each SBP block requires at least eight parallel cells.

```yaml
solver:
  backend: auto
  parallel_closure: sbp_4_2_linked
  sbp_damping: upwind
  sbp_disp: 0.1
```

The default `sbp_damping: curvature` and `upwind` are mutually exclusive. `sbp_disp` scales either one. Its default of 0.1 is provisional and the same number gives different spectral damping in the two forms. JAX and CUDA support both damping forms. The `auto` backend selects CUDA when a GPU and the compiled library are available. Rebuild the library after updating the kernels.

Linked SBP splits incoming and outgoing characteristics using the field response at the open block endpoint. Analytic geometries supply endpoint values directly. For cell-centred geometry such as GKW `geom.dat`, the solver reconstructs the magnetic field and perpendicular metric before evaluating the endpoint field response. The [numerics guide](../numerics/index.md#sbp-open-faces-with-sampled-geometry) gives the reconstruction and its accuracy.

### Initial condition

| Key | Default | Meaning |
|---|---|---|
| `finit` | `cosine2` | `cosine2`, `cosine`, `cosine3`, `sine`, `noise`, `gnoise` or `zonal` |
| `amp_init` | 1e-4 | initial amplitude |

### Dissipation

| Key | Default | Meaning |
|---|---|---|
| `sbp_disp` | 0.1 | parallel (s) damping strength of the SBP closure. An error with `native` |
| `disp_par` | 1.0 | parallel (s) dissipation of the `native` stencil, as in GKW. An error with SBP |
| `disp_vp` | 0.2 | parallel-velocity dissipation |
| `disp_x`, `disp_y` | 0.1 | radial and binormal hyper-dissipation |
| `idisp` | 2 | 1 for local speed, 2 for RMS speed. Negative GKW values change the derivative order and are unsupported |
| `disp_par_conserve` | 0 | conservative parallel dissipation (1, 2 or 3, see {class}`~gyaradax.core.params.GKParams`) |
| `disp_par_conserve_kycut` | 0 | apply it only up to this $k_\theta\rho$ |

### Electromagnetic fields

| Key | Default | Meaning |
|---|---|---|
| `nlapar` | false | evolve $A_\parallel$ |
| `nlbpar` | false | evolve $B_\parallel$ |

The plasma $\beta$ is set in `physics`.

### Backend and kernels

See {doc}`../performance/index` for when to use them.

| Key | Default | Meaning |
|---|---|---|
| `backend` | `cuda` | Requires a GPU and compiled kernels. Choose `jax` for CPU runs or `auto` to use CUDA when available |
| `mixed_precision` | true | FP32 FFTs in the nonlinear term |
| `fused_linear` | false | Fuse the native CUDA stencil with RK4. Electromagnetic and projected updates require one device. On CUDA SBP, fuse local collisions into the volume sweep when the magnetic moment axis is local and momentum and energy corrections are off |
| `linear_arith` | `fp64` | CUDA double-single arithmetic (`ds`) requires `parallel_closure: native` |
| `fused_bracket` | false | CUDA mixed precision only. Pack and unpack inside the cuFFT callbacks. FP64 already uses callbacks. |

The JAX bracket packs each field’s two derivatives into one complex inverse FFT (Z2Z). A real forward FFT returns the product to spectral space. The `mixed_precision` setting selects FP32 or FP64 for both transforms.

The default CUDA bracket uses cuFFT for columns and cuFFTDx for rows, with explicit packing and unpacking (`mixed_precision: true`, `fused_bracket: false`). The transforms and real-space product use FP32. The state and RK accumulation stay in FP64.

Use `--fused-bracket` to move packing and unpacking into cuFFT callbacks in mixed precision. Its speed depends on the grid and GPU. With `--dp`, the bracket uses FP64 and always uses callbacks.

`GYARADAX_BRACKET_MRAD` selects the padded X length. The default `auto` searches for an alias-free single-pass cuFFT length. Use `native` for the GKW length or a positive integer to benchmark a specific size. Check row coverage for both precisions with `gyaradax info`.

## `physics`

| Key | Meaning |
|---|---|
| `rlt`, `rln` | gradients $R/L_T$, $R/L_n$ |
| `mas`, `tmp`, `de`, `signz` | mass, temperature, density and charge, relative to the reference |
| `tmp_e`, `de_e` | temperature and density of the adiabatic electrons; default `tmp` and `signz * de` |
| `vthrat` | thermal-velocity ratio, default $\sqrt{T/m}$ |
| `beta` | reference plasma $\beta$ (electromagnetic runs) |
| `betaprime` | pressure-gradient correction of the curvature drift |
| `drift_gradp_type` | `full_drift` or `curv_only`, as GKW |

Species values are scalars for one species and lists (ions first) for several.

Set rigid toroidal rotation with `physics.vcor` and the velocity gradient with `physics.uprim` per species. GKW input uses `rotation.vcor` and `species.uprim`.

## `geometry`

| Key | Meaning |
|---|---|
| `geometry_model` | `circ` (default), `s-alpha` or `miller` |
| `q`, `shat`, `eps` | safety factor, magnetic shear, inverse aspect ratio |
| `signB`, `Rref` | sign of the field, reference major radius |
| `kappa`, `delta`, `square`, `skappa`, `sdelta`, `ssquare`, `Zmil`, `dRmil`, `dZmil` | Miller shape |
| `gradp`, `gradp_type` | Miller pressure gradient of the equilibrium, as GKW's `geom` namelist: `gradp_type` is `alpha`, `alpha_mhd`, `pprime`, `beta_prime_input` (each takes `gradp`) or `beta_prime` (takes `physics.betaprime`, so the equilibrium and the drift share one value); supply the corresponding value explicitly, including zero; omitting both geometry keys leaves the Miller equilibrium unshifted |

For the nonlinear CFL estimate, the solver uses the mode spacing from the geometry. In a direction with only one mode, it uses the configured kxmax or kymax (default 1.0).

## `grid`

| Key | Meaning |
|---|---|
| `nvpar`, `nmu`, `ns`, `nkx`, `nky` | resolution |
| `adiabatic_electrons` | adiabatic (true) or kinetic electrons |
| `vpar_max` | velocity box, in thermal velocities |
| `nperiod` | the field line covers `2 nperiod - 1` poloidal turns |
| `krhomax` | largest $k_\theta\rho$ |
| `ikxspace` | sets the kx spacing from the shear |

### Choosing the grid

- For a sheared box, `nkx` and `ikxspace` fix the radial box. The kx spacing follows the magnetic shear, so that at the `iy`-th ky the modes `(2 nperiod - 1) ikxspace iy` cells apart connect through the ends of the field line. Kinetic runs need a larger `nkx` than adiabatic ones: `configs/kinetic/nonlinear/benchmark.yaml` uses 192, `configs/adiabatic/nonlinear/itg_high_shear.yaml` 85.
- With zero shear and multiple ky modes, each Fourier mode connects to itself. Set `geometry.kxmax` to specify the radial extent.
- With `nky = 1`, `krhomax = 0` selects a periodic zonal mode. A finite ky selects open ends.
- `ns` points cover `2 nperiod - 1` poloidal turns. Linear benchmarks need enough of them to resolve Landau damping: the Cyclone Base Case uses `ns = 160` with `nperiod = 5`. At `ns = 16` its growth rates come out too high.
- The FFT lengths of the nonlinear term follow from `nkx` and `nky`, see
  {doc}`../performance/index` for sizes that run fastest.

## `collisions`

The section switches collisions on (`enabled: true` by default once present). The defaults are GKW's. With a constrained SBP origin, the term switches `pitch_angle`, `en_scatter` and `friction`, and the corrections `mom_conservation` and `ene_conservation`, control the [nine-point collision stencil](../numerics/index.md#collisions) at nonzero wave number only. The origin exchanges momentum and energy between kinetic species through the Landau operator linearized at their configured Maxwellian temperatures. Its physical velocity scale is fixed by species temperature and mass. A configured adiabatic electron collision background supplies test-particle diffusion and drag. Background temperatures are held fixed.

When a GKW deck includes additional collision partners, `gyaradax convert` writes `collisions.background`. It lists **all** collision partners in deck order, including evolved species, as equal-length arrays of `mas`, `signz`, `tmp` and `de`. The solver derives thermal speeds from mass and temperature. Without this section the evolved species supply the background. The [interop writers](../applications/interop.md) can export an adiabatic electron alongside the kinetic species when the target code supports that electron model. They reject additional collision partners.

| Key | Default | Meaning |
|---|---|---|
| `pitch_angle`, `en_scatter`, `friction` | true | the three parts of the operator |
| `freq_override` | false | use `freq` instead of the Coulomb-log frequencies |
| `freq` | 0 | reference collision prefactor with `freq_override`; equals the ion-ion rate for singly charged ions with unit reference density, temperature and mass |
| `rref`, `nref`, `tref` | 1 | references of the Coulomb logs: m, 10^19 m^-3, keV |
| `mass_conserve` | false | zero flux through the velocity boundaries |
| `mom_conservation`, `ene_conservation` | false | momentum and energy conservation (Xu) |

## `sharding`

| Key | Meaning |
|---|---|
| `n_gpus` | number of GPUs, layout chosen from the grid |
| `n_gpus_sp`, `n_gpus_vp`, `n_gpus_mu` | explicit layout over species, $v_\parallel$ and $\mu$ |

## `debug`

| Key | Meaning |
|---|---|
| `telemetry` | write `telemetry.jsonl` |
| `profile` | trace one block with the JAX profiler |

The reported constrained adiabatic origin potential uses the cut-cell charge with its flux-surface average removed.
