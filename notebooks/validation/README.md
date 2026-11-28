# Analytical validation in four codes

Analytical test cases run in gyaradax (this repository, master) and in the reference codes GKW, CGYRO and GENE. Every code is judged against the theory on its own, with a tolerance fixed per case before the comparison; each notebook prints a deviation table (value, theory, relative error, tolerance, verdict) for every code and case, and says when a code could not run a case and why. Code-to-code comparisons without an analytic reference (Cyclone kinetic spectra, TEM, the Waltz beta scan) are a separate layer and are not here.

Each notebook loads small caches from `data/<notebook>/` and makes the figures in `figs/`. The runs are in `scripts/validation/`: `zonal_gam.py`, `collisions.py`, `kinetic.py`, `electromagnetic.py` (gyaradax and GKW) and `codes/cgyro.py`, `codes/gene.py` (deck writers, runners and readers of the reference codes). A notebook reruns a missing cache in a fresh process. The caches (about 28 MB) are not in the repository; the notebooks are stored with their outputs, and the scripts regenerate the caches.

## Cases

| Notebook | Case | Theory | Parameters | Codes |
|---|---|---|---|---|
| `zonal_gam` | Z1 residual against eps | Xiao, Catto, Dorland, PoP 14, 055910 (2007), eq. (24); Monreal et al., PPCF 58, 045018 (2016), eqs. (44)-(45) | circular, q 1.3, k_x rho_ref 0.025, eps 0.05-0.3 | all |
| `zonal_gam` | Z2 residual against k_r rho_i | Monreal et al. (2016) eqs. (44)-(45) with each code's initial condition; Xiao and Catto, PoP 13, 102311 (2006), eq. (23) | circular, q 1.4, eps 0.1 | all |
| `zonal_gam` | Z3 residual against elongation | Xiao and Catto, PoP 13, 082307 (2006), as XCD (2007) eqs. (22)-(23) | Miller, q 1.4, eps 0.1, kappa 1-3 | all |
| `zonal_gam` | Z4 GAM frequency and damping | Sugama and Watanabe, JPP 72, 825 (2006), eq. (2.9); erratum JPP 74, 139 (2008), eqs. (2)-(4) | circular, eps 0.1, k_x rho_ref 0.055, q 1.5-3.5 | all |
| `collisions` | C1 collisional decay of the residual | Xiao, Catto, Molvig, PoP 14, 032302 (2007) as XCD (2007) eq. (26); Hinton and Rosenbluth, PPCF 41, A653 (1999), eqs. (22)-(23), (32), (37) | as Z2 with k_x 0.01, eps 0.1 and 0.2, nu 1e-3 and 2e-3 | all |
| `collisions` | S1 slowing down of a fast pulse | GKW manual, collisions chapter, "Direct benchmarks"; NRL formulary nu_s; first-moment identity | k_x = k_y = 0, U_0 = 3 v_th | gyaradax, GKW |
| `collisions` | S2 conservation and relaxation | properties of the linearised operator | k_x = k_y = 0 | gyaradax |
| `kinetic` | K1 ion acoustic wave, Landau damping | uniform-plasma gyrokinetic dispersion relation with Z(xi) (derived in `electromagnetic.ipynb`) | k_y 0, q 0.05 (k_par R 20), adiabatic electrons, k_x and T_e/T_i scans | all |
| `electromagnetic` | E1 kinetic shear Alfven wave | uniform-plasma gyrokinetic dispersion relation with A_par | k_y 0, q 1, kinetic ions and electrons, beta = m_e/m_i and 0.1 m_e/m_i, k_perp d_e 0.03-3 | all |

The tolerances, initial conditions, operator options and conversions of each case are stated at the top of its notebook.

## Codes

| Code | Version | Build | Notes |
|---|---|---|---|
| gyaradax | master (5a31042), JAX backend, FP64 | H100 and H200 GPUs | direct API runs (`compute_geometry`, `GKParams`, `gk_run`) |
| GKW | d3c02d8a (0.4-b1-1250) | CPU, gfortran, Open MPI | K1, E1 and S1 start from a restart file written by the scripts |
| CGYRO | gacode 1df9cdc | CPU and GPU builds (NVHPC) | Miller circle for the circular cases; Z4 judged with E_MAX 16 (the default 8 cuts the GAM resonance) |
| GENE | 3.1 (release-3.1, 30fee7166) | CPU, gfortran (licensed, owner-only build) | slab for K1 and E1. Cite: Jenko et al., PoP 7, 1904 (2000); genecode.org |

GENE is licensed software: no GENE source or binaries are in this repository; its run directories are outside it. The GENE deck writer in `scripts/validation/codes/gene.py` is our own code.

## Known limitations of gyaradax master met here

- Adiabatic electrons take the ion temperature and density: the Boltzmann term in `gyaradax/operators/poisson.py` is built from the kinetic ion's `tmp` and `de`, and the GKW import drops the electron species block, so a deck with T_e != T_i runs at T_e = T_i. The K1 T_e/T_i scan therefore uses ion charge Z = tau and k_x Z (an exact mapping for this Boltzmann term, see `kinetic.ipynb`); GKW and CGYRO set T_e directly.
- Ion species with |Z| != 1 or several ion species: the density is counted twice (fix on branch `fix/multi-species-charge`, not merged). The error goes with the ion density, which is 1 in all runs here, so no case is affected; the K1 points at Z = tau agree with GKW (T_e set directly) to 0.1-0.2 % in the frequency.

## Normalisation

GKW units throughout: lengths in R_ref, velocities in v_th,ref = sqrt(2 T_ref / m_ref), time in R_ref / v_th,ref, rho_ref = m_ref v_th,ref / (e B_ref), ions are the reference species. CGYRO runs with a = R_ref (RMIN = eps, RMAJ = 1): t_GKW = sqrt(2) t_CGYRO, k rho_ref = sqrt(2) b_u k rho_s with b_u = B_unit / B_ref. GENE runs with L_ref = R_ref: k_GENE = k_GKW / sqrt(2), t_GKW = sqrt(2) t_GENE, coll_GENE = coll_freq / 2^(3/2). Each cache stores its conversions in `meta`.

## Grids

Every case has a base grid (a test grid, not a production grid, labelled so in the notebooks) and one finer grid at one or two scan points; the notebooks print the base and fine values side by side.

## Rerun

The scripts take the machine-specific settings from environment variables:

| Variable | Used by | Meaning |
|---|---|---|
| `VALIDATION_RUNS` | all runs | directory for run directories (`runs/<code>/...` below it); not needed to load caches |
| `GYX_PYTHON` | notebooks | Python of the gyaradax environment for reruns (default: the running one) |
| `GKW_BIN`, `GKW_ENV` | GKW | the GKW binary, and a script to source before `mpirun` (optional) |
| `VALIDATION_MPI_FLAGS` | GKW, GENE | extra `mpirun` flags, for example to keep Open MPI on shared memory |
| `CGYRO_ENV_CPU`, `CGYRO_ENV_GPU` | CGYRO | scripts that put the CPU or GPU build of `cgyro` on the path |
| `GENE_BIN_CPU`, `GENE_BIN_GPU` | GENE | the GENE binaries (linked into each run directory, never copied) |
| `GENE_LIBRARY_PATH`, `GENE_MPI_BIN` | GENE | extra library and MPI paths (optional) |

```bash
export PYTHONPATH=$PWD VALIDATION_RUNS=/scratch/validation
export CUDA_DEVICE_ORDER=PCI_BUS_ID XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0
python scripts/validation/zonal_gam.py --code gyaradax --case z1 [--grid fine]
JAX_PLATFORMS=cpu python scripts/validation/zonal_gam.py --code gkw --case z1 --cores 32
python scripts/validation/codes/cgyro.py --case z1 [--grid fine] [--gpu-host HOST --gpus 0 1] [--collect]
python scripts/validation/codes/gene.py --case z1 [--grid fine] [--collect]
```

With `GYX_GPU=<n>` a notebook reruns missing gyaradax caches on that GPU; `VALIDATION_NO_RUN=1` disables all reruns.
