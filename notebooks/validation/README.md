# Analytical verification reports for four codes

The notebooks compare each solver with the analytical prediction using the tolerances listed for each case. The gyaradax and GKW drivers in `verification/` use interop for case setup, input generation and units. CGYRO and GENE traces can be supplied as optional reference data. The documentation figures and tables record the original four-code campaign at the revisions below.

These notebooks only read saved traces and display figures inline. They never start a solver or write results. Start Jupyter from the repository root with `PYTHONPATH=$PWD` and an absolute `VALIDATION_DATA` directory. The default is `notebooks/validation/data`. Use the project Python environment with Matplotlib and a Jupyter kernel. Missing files and unresolved measurements appear as incomplete. A diagnostic point lies outside a comparison's stated range or has no acceptance limit. The summaries count individual measurements and compute cross-code gaps before rounding.

K1 and E1 reproduce the archived near-uniform circular setup for gyaradax, GKW and CGYRO, with GENE in slab geometry. Current uniform slab studies have separate controls. Z1 fits the flux-surface potential over times 40–75 in GKW units. The late-time RMS residual is a different observable.

## Cases

| Notebook | Case | Theory | Parameters | Codes |
|---|---|---|---|---|
| `kinetic` | K1 ion acoustic wave | kinetic ion dispersion with Boltzmann electrons | q 0.05, scan k_x at equal temperatures and T_e/T_i at k_x 0.05 | all |
| `electromagnetic` | E1 shear Alfvén wave | uniform electromagnetic dispersion | q 1, beta at 1 and 0.1 times the electron-to-ion mass ratio | all |
| `zonal_gam` | Z1 residual against eps | Xiao, Catto, Dorland, PoP 14, 055910 (2007), eq. (24); Monreal et al., PPCF 58, 045018 (2016), eqs. (44)-(45) | circular, q 1.3, k_x rho_ref 0.025, eps 0.05-0.3 | all |
| `zonal_gam` | Z2 residual against k_r rho_i | Monreal et al. (2016) eqs. (44)-(45) with each code's initial condition; Xiao and Catto, PoP 13, 102311 (2006), eq. (23) | circular, q 1.4, eps 0.1 | all |
| `zonal_gam` | Z3 residual against elongation | Xiao and Catto, PoP 13, 082307 (2006), as XCD (2007) eqs. (22)-(23) | Miller, q 1.4, eps 0.1, kappa 1-3 | all |
| `zonal_gam` | Z4 GAM frequency and damping | Sugama and Watanabe, JPP 72, 825 (2006), eq. (2.9); erratum JPP 74, 139 (2008), eqs. (2)-(4) | circular, eps 0.1, k_x rho_ref 0.055, q 1.5-3.5 | all |
| `collisions` | C1 collisional decay of the residual | Xiao, Catto, Molvig, PoP 14, 032302 (2007) as XCD (2007) eq. (26); Hinton and Rosenbluth, PPCF 41, A653 (1999), eqs. (22)-(23), (32), (37) | as Z2 with k_x 0.01, eps 0.1 and 0.2, nu 1e-3 and 2e-3 | all |
| `collisions` | S1 slowing down of a fast pulse | GKW manual, collisions chapter, "Direct benchmarks"; NRL formulary nu_s; first-moment identity | k_x = k_y = 0, U_0 = 3 v_th | gyaradax, GKW |
| `collisions` | S2 conservation and relaxation | properties of the linearised operator | k_x = k_y = 0 | gyaradax |

## Archived revisions

| Code | Revision | Hardware | Notes |
|---|---|---|---|
| gyaradax | master (5a31042), JAX backend | H100 and H200 GPUs | archived K1 used the charge and radial-wavenumber mapping in `kinetic.ipynb` |
| GKW | d3c02d8a (0.4-b1-1250) | CPU, gfortran, Open MPI | K1, E1 and S1 start from a restart file written by the validation driver |
| CGYRO | gacode 1df9cdc | CPU and GPU builds (NVHPC) | Miller circle for the circular cases; Z4 judged with E_MAX 16 |
| GENE | 3.1 (release-3.1, 30fee7166) | CPU, gfortran | slab for K1 and E1 |

The current gyaradax drivers use FP64 and set the K1 adiabatic electron temperature directly. The gyaradax and GKW drivers set all numerical dissipation coefficients to zero in Z1–Z4, C1 and C1full. The original gyaradax and GKW traces for these cases used `disp_par = 0.01`. The current reports reject those traces to keep the controls separate. Use a separate `VALIDATION_DATA` directory for the new runs to keep the archived traces.

## Normalisation

GKW units throughout: lengths in R_ref, velocities in v_th,ref = sqrt(2 T_ref / m_ref), time in R_ref / v_th,ref, rho_ref = m_ref v_th,ref / (e B_ref), ions are the reference species. CGYRO runs with a = R_ref (RMIN = eps, RMAJ = 1): t_GKW = sqrt(2) t_CGYRO, k rho_ref = sqrt(2) b_u k rho_s with b_u = B_unit / B_ref. GENE runs with L_ref = R_ref: k_GENE = k_GKW / sqrt(2), t_GKW = sqrt(2) t_GENE, coll_GENE = coll_freq / 2^(3/2). For Z4, the finite-orbit term uses $k_r v_{Ti}/\Omega_i$ with $v_{Ti}=\sqrt{2T_i/m_i}$, giving 0.055 on the test grid.

## Grids

The reports print matched base and fine measurements where available. These are diagnostic comparisons on test grids. S2 reports endpoint changes and relaxation on the supplied grid.

## Generate traces separately

The drivers take the machine-specific settings from environment variables:

| Variable | Used by | Meaning |
|---|---|---|
| `VALIDATION_RUNS` | GKW | directory for run directories (`runs/<code>/...` below it); not needed to load caches |
| `VALIDATION_DATA` | notebooks and drivers | directory of NPZ traces |
| `GKW_BIN`, `GKW_ENV` | GKW | the GKW binary, and a script to source before `mpirun` (optional) |
| `VALIDATION_MPI_FLAGS` | GKW | extra `mpirun` flags, for example to keep Open MPI on shared memory |

From the repository root:

```bash
export PYTHONPATH=$PWD
export VALIDATION_DATA=/scratch/validation/data
export VALIDATION_RUNS=/scratch/validation
export CUDA_DEVICE_ORDER=PCI_BUS_ID XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0
python -m verification.zonal_gam --code gyaradax --case z1
python -m verification.kinetic --code gyaradax --case k1
python -m verification.kinetic --code gyaradax --case k1kx --grid fine
python -m verification.collisions --code gyaradax --case c1
python -m verification.electromagnetic --code gyaradax --case e1 --grid conv
JAX_PLATFORMS=cpu python -m verification.zonal_gam --code gkw --case z1 --cores 32
JAX_PLATFORMS=cpu python -m verification.electromagnetic --code gkw --case e1 --grid conv
```

These examples generate individual inputs. Select `--grid fine` for refinement, `--grid wide` for Z4 velocity coverage, and `--bg all` for the additional gyaradax C1 background. E1 scores the `conv` grid for both drivers. Repeat with `--beta 2.724486e-5` for the lower beta. The CGYRO Z4 score requires the `_wide` file. No base-grid value substitutes for a missing judged grid.

To execute the reports without overwriting notebooks, use a Jupyter kernel with the project dependencies and run from the repository root.

```bash
PYTHONPATH=$PWD jupyter nbconvert --execute --to notebook --stdout notebooks/validation/*.ipynb >/dev/null
```

## Reference trace files

For a reference code, place `<code>_<case>[_<grid>].npz` under the notebook's data subdirectory, using lowercase code and case names. Base-grid files omit the grid suffix. The gyaradax and GKW E1 drivers append the beta before the grid suffix, for example `gyaradax_e1_beta2.724e-04_conv.npz`; the CGYRO and GENE E1 reference files combine both betas in one trace file per grid. Each wave or zonal file stores the GKW-normalised time `t` and the complex diagnostic `y`, one row per scan point, and the scan coordinates such as `eps`, `kx`, `q`, `te_ti`, `beta` or `kde`. The time axis can be shared or per point. Padding uses NaN. Store diagnostic metadata as a JSON string named `meta`, including the code, resolution and initial condition. S1 uses the mean velocity `u` on `t` and distribution snapshots `f` on `t_f` with velocity grids `vpar` and `vperp`. S2 uses per-operator moment histories and relaxation distances. Each notebook defines the particular diagnostic and coordinates used by its fits. The original CGYRO and GENE launch environments and archived traces were specific to the campaign.
