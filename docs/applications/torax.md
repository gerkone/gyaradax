# gyaradax in TORAX

`gyaradax.transport` adds two TORAX transport models. Importing it registers them.

- **`ql-gyx`**: quasilinear. At each `rho_match` radius it runs one linear gyaradax solve
  (all ky at once, until the growth rates converge or for a fixed time), then applies a saturation rule.
  The weights, saturation rules and calibrations are described in {doc}`quasilinear`.
- **`nl-gyx`**: nonlinear. At each `rho_match` radius it runs a nonlinear simulation and
  averages the fluxes over its last blocks, with adiabatic or kinetic electrons. This is ground
  truth for validation, not for routine transport runs.

Both interpolate the fluxes between the radii onto the TORAX grid and convert them from GKW
gyroBohm units (a factor 2 sqrt 2 from GKW's v_th = sqrt(2T/m)).

## Install

The models need TORAX 2. They register through its plugin API (`torax.transport.register_transport_model`) and reuse its quasilinear helpers, so the extra pins a minor release.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e "path/to/gyaradax[torax]"
.venv/bin/pip install "jax[cuda13]==<the installed jax version>"   # for a GPU
```

## Example: ITER hybrid with ql-gyx

`gyaradax/transport/cases/iterhybrid.py` is TORAX's `iterhybrid_predictor_corrector` example with
ql-gyx in QLKNN's place:

```python
QL = {
    "model_name": "ql-gyx",
    "rho_min": 0.15,
    "rho_max": 0.95,
    "rho_match": (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    "kinetic": True,  # 32x12x18x31x32, two species
    "rule": "sat2",
    "backend": "cuda",
    "fused_linear": True,
    "linear_time": 30.0,  # length of every linear run, in R/v_th
    "spinup_time": 500.0,  # taken first by the cold run
    "warm_start": True,
}
```

Each radius is its own solve on one device (radius k on GPU k mod the GPU count), the GPUs in parallel and independent of each other, so the eight radii run one per GPU on an 8-GPU node. TORAX itself runs on the CPU: importing `gyaradax.transport` makes the CPU JAX's default device. Every call runs for 30 $R/v_{th}$ and measures the growth rates and weights over all of it ({doc}`quasilinear`). The first call is cold and takes 500 $R/v_{th}$ before that; every later call continues that radius's previous distribution, kept on its GPU. On the `kinetic` grid, a radius whose ikxspace changes (shat crossing a choice) starts cold again, since its kx connectivity changed.

Run it as a TORAX config file, or from Python:

```bash
run_torax --config=gyaradax/transport/cases/iterhybrid.py
```

```python
import torax
from gyaradax.transport.cases import iterhybrid

history = torax.run_simulation(torax.ToraxConfig.from_dict(iterhybrid.CONFIG))
output = history.simulation_output_to_xr()
```

Any other TORAX config uses the models the same way, after `import gyaradax.transport`.

### Evolved profiles

The figure shows iterhybrid with three transport models. The top row has the profiles, the bottom row the turbulent coefficients TORAX received.

- `ql-gyx` with `sat2`, kinetic electrons and the 8 radii above, on the `kinetic` grid (191 kx) with constants fitted on that grid.
- QLKNN as shipped by TORAX.
- TORAX's `tglf` model with the TGLF settings of UKAEA's `MultiMachineHyper_1Aug25` surrogate ({doc}`Zanisi et al. 2025 <../references>`). TORAX's defaults are different (SAT0), so the settings go into the model's config:

```python
"tglf_settings": {
    "SAT_RULE": 2, "KYGRID_MODEL": 4, "NXGRID": 16, "NBASIS_MAX": 6, "NBASIS_MIN": 2,
    "USE_MHD_RULE": False, "ALPHA_ZF": -1.0, "FILTER": 2.0,
}
```

![iterhybrid with ql-gyx, QLKNN and TGLF](figures/torax_iterhybrid_sat2.png)

Each run restarts from the QLKNN solution at t = 20 s, where the profiles are stationary, and is shown at its last time. Over the last 2 s of each run the temperatures and the density change by less than 1 %, and the fusion gain by 0.05 % (QLKNN), 0.2 % (TGLF) and 1.9 % (`ql-gyx`).

The `ql-gyx` run differs from the example in two more ways. It used earlier versions of `sat2` up to t = 35.5 s and this one from there to t = 41 s. Its linear solves stopped once the growth rates had converged, tested for each ky separately, instead of running for a fixed time.

To run the example from the same state, run QLKNN to t = 20 s first, then restart `ql-gyx` from its output. With fewer GPUs than radii the radii share them.

```python
import copy

import torax
from torax.examples import iterhybrid_predictor_corrector

from gyaradax.transport.cases import iterhybrid

ref = copy.deepcopy(iterhybrid_predictor_corrector.CONFIG)
ref["time_step_calculator"].update(t_final=20.0, max_steps=2000)
torax.run_simulation(torax.ToraxConfig.from_dict(ref)).simulation_output_to_xr().to_netcdf("iterhybrid_qlknn.nc")

cfg = copy.deepcopy(iterhybrid.CONFIG)
cfg["time_step_calculator"]["t_final"] = 25.0
cfg["restart"] = {"filename": "iterhybrid_qlknn.nc", "time": 20.0, "do_restart": True, "stitch": False}
cfg["transport"]["core_transport_models"]["turbulent"]["diagnostics_path"] = "calls.jsonl"
history = torax.run_simulation(torax.ToraxConfig.from_dict(cfg))
history.simulation_output_to_xr().to_netcdf("iterhybrid_ql_gyx.nc")
```

TORAX writes nothing until the run ends; `calls.jsonl` has one row per call and radius as the run goes, with the TORAX time `t`, so progress can be followed there.

## Configuration

| field | models | default | meaning |
|---|---|---|---|
| `rho_match` | both | 0.35, 0.55, 0.75, 0.875 | the radii that run gyaradax |
| `grid_preset` | both | from `kinetic` | `adiabatic` (32x8x16x85x32), `kinetic` (32x12x18x191x32, two species) or `kinetic_linear` (32x12x18x31x32, two species, `ikxspace` 1). With kinetic electrons `nl-gyx` takes `kinetic` and `ql-gyx` takes `kinetic_linear` |
| `nvpar`, `nmu`, `ns`, `nkx`, `nky`, `ikxspace`, `krhomax` | both | from the preset | flux-tube grid; `adiabatic` and `kinetic` are the validated nonlinear grids |
| `backend`, `mixed_precision`, `fused_linear` | both | `jax`, true, true | `jax` keeps the call differentiable; `cuda` + `fused_linear` is the fastest |
| `linear_arith` | both | `fp64` | CUDA: `ds` runs the linear RHS in double-single arithmetic, faster on weak-FP64 GPUs such as B300 |
| `kinetic`, `em` | both | false | kinetic electrons, A_par (experimental) |
| `collisions` | both | true | linearised Fokker-Planck collisions, with frequencies from the local n_e and T_i (as `coll_nref`, `coll_tref`) and R_major (`coll_rref`) |
| `ikxspace_choices`, `ikxspace_per_shat` | both | `kinetic` preset: 1, 2, 3, 4, 6, 8, 12, 16; 6.53 | per radius, ikxspace is the largest choice below floor(6.53 abs(s_hat)); empty keeps the fixed `ikxspace`. Each choice a radius reaches is compiled once per GPU |
| `diagnostics_path` | both | | one jsonl row per call and radius: local parameters, fluxes, growth rates per ky, steps, wall time and the TORAX time `t` of the call |
| `rule`, `rule_options` | ql | `sat2` | saturation rule (`sat2`, `canonical`, `sat0`), and its options |
| `calibration`, `cn` | ql | `auto` | calibration name or JSON path (`auto`: the rule's default in `gyaradax/quasilinear/weights/`, `sat2_v5` or `canonical_v4`), with parameters per electron model shared by every flux channel; with kinetic electrons `canonical_v4` needs `grid_preset: kinetic`; `cn` instead sets the amplitude |
| `n_steps_linear`, `early_stop` | ql | 2000, true | cap on RK4 steps, and stopping on converged growth rates |
| `linear_time`, `spinup_time` | ql | | set together: length in $R/v_{th}$ of every linear run, all of it measured, and the time a cold run takes before that; `n_steps_linear`, `warm_start_steps` and `early_stop` are then not used |
| `warm_start`, `warm_start_steps` | ql | true, 1000 | start each radius from its final distribution of the previous transport call, kept on its device (cold when the ikxspace changes), and the step cap of such a warm solve |
| `n_steps_nl`, `nl_tail_blocks`, `nl_block` | nl | 30000, 12, 500 | run length and averaging window |

The local inputs at each radius are R/L_Ti, R/L_Te, R/L_n, q, s_hat, eps, T_e/T_i, n_e and T_i from
the TORAX profiles, clipped into a fixed box (`_*_MIN`, `_*_MAX` in `gyaradax/transport/base.py`). The flux tube is circular with a pure deuterium plasma: shaping, impurities, Z_eff and a DT main ion are not modelled yet. The remaining fields (`vpar_max`, `gkparams_dt`, and TORAX's particle-transport options `DV_effective`, `An_min`) are in `GyaradaxConfig` in the same file.

A solve that does not stay finite hands TORAX NaN fluxes, which stops the run; its diagnostics row keeps the raw values. The warm-start distributions stay in a module-level dict on the GPUs rather than in TORAX's per-model `component_state`, which lives in TORAX's CPU loop and is written to its output.
