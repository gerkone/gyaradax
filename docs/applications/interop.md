# Other codes

`gyaradax.interop` translates a run between gyaradax and the flux-tube codes GKW, CGYRO, GENE and GX. One gyaradax config can be written as each code's input, each code's input can be read back into a gyaradax config, and the integrated outputs of a run of any of them (time axis, available growth rates and frequencies, and fluxes per species) can be read into one form and converted to gyaradax units.

Every code is an object with the same methods, registered by name: `interop.get("gene")` returns a {class}`~gyaradax.interop.base.Code` with `write_input`, `read_input`, `read_output`, `reference` and `unsupported` (`interop.codes()` lists them: gyaradax, gkw, gene, cgyro, gx). Any two codes translate through gyaradax's units.

## Use

```python
from omegaconf import OmegaConf
from gyaradax import interop
from gyaradax.interop import case_from_config, config_from_case

gkw = interop.get("gkw")

case = case_from_config(OmegaConf.load("configs/kinetic/linear/itg_mid_flux.yaml"))
for name in interop.codes():
    print(name, interop.get(name).unsupported(case))   # what each deck cannot express
gkw.write_input(case, "gkw/input.dat")
back = config_from_case(gkw.read_input("gkw/input.dat"))
```

This case has circular geometry and collisions with the Coulomb-log references, so `unsupported` lists them for the codes that cannot express them (CGYRO and GX have no circular model; GENE, CGYRO and GX take collisions only with `freq_override`), and their writers raise.

{class}`~gyaradax.interop.case.Case` holds a run in gyaradax (GKW) units and names. Every writer takes an optional `native` dict of raw keys of the target code, applied last, for resolution and numerics that have no gyaradax counterpart. Features a code cannot represent raise `NotImplementedError` with the full list of reasons (`unsupported(case)` returns it), instead of being dropped; readers do the same for deck features without a counterpart (rotation, flow shear, profile shear, other equilibria). The gyaradax YAML writer requires one kinetic ion species with adiabatic electrons.

### Write one case for every code

The nonlinear Cyclone deck of GX's benchmarks, read into a case and written for gyaradax, GKW, GENE and CGYRO:

```python
from dataclasses import replace

from omegaconf import OmegaConf
from gyaradax.interop import config_from_case, get

cgyro, gene, gkw, gx = (get(name) for name in ("cgyro", "gene", "gkw", "gx"))

case = gx.read_input("cyclone_miller_adiabatic_electrons.in")
case = replace(case, nvpar=32, nmu=8, vpar_max=3.0, dt=0.01, n_steps=21000)

OmegaConf.save(OmegaConf.create(config_from_case(case)), "gyaradax/config.yaml")
gkw.write_input(case, "gkw/input.dat", max_ranks=64)
gene.write_input(case, "gene/parameters", native={"box": {"nx0": 128, "nz0": 24, "nv0": 32, "nw0": 8}, "general": {"hyp_z": -1.0}})
cgyro.write_input(case, "cgyro/input.cgyro", native={"N_XI": 24, "N_ENERGY": 12})
```

The case keeps the box of the GX deck (127 x 22 modes, `ikxspace = 5`, $k_{\theta,\mathrm{max}}\rho = 0.90$, `ns = 24`); `dataclasses.replace` sets the velocity grid and the run time. Each writer turns the box into the code's own keys (GENE `kymin`, `nexc`; CGYRO `KY`, `BOX_SIZE`, `N_RADIAL`; GKW `krhomax`, `ikxspace`), and `native` sets what is the code's own choice.

### Read another code's output

```python
from gyaradax.interop import get

gx = get("gx")

run = gx.read_output("gx/cyclone.out.nc")    # GX units
q = run.to_gkw()                             # gyaradax units
late = q.time >= 0.7 * q.time[-1]
q.heat_flux[late, 0].mean()                  # ion heat flux over the last 30 %: 17.7
q.final(window=0.3 * q.time[-1])             # the same, with growth rates and the other fluxes
```

`gkw.read_output`, `gene.read_output`, `cgyro.read_output` and `get("gyaradax").read_output` (gyaradax run directories) return the same {class}`~gyaradax.interop.quantities.Integrated`.

GKW species labels and flux columns follow the exported deck order, including when `read_output` receives the original case used to write the deck.

### Convert single values

```python
from gyaradax.interop import GKW, convert, get

cgyro, gx = get("cgyro"), get("gx")

ref_gx, ref_cgyro = gx.reference(case), cgyro.reference(case)
convert(6.5, ref_gx, GKW, "heat_flux")      # GX Q_i 6.5 -> 17.7 in gyaradax units
convert(400.0, ref_gx, GKW, "time")         # t = 400 a/v_t -> 203.6 R/v_th
convert(0.1, ref_gx, GKW, "ky")             # GX k_y = 0.1 -> k_theta rho = 0.121
convert(1.0, GKW, ref_cgyro, "heat_flux")   # 1 in gyaradax units -> 0.379 in CGYRO units
```

`kind` is one of `time`, `rate`, `frequency`, `ky`, `kperp`, `particle_flux`, `heat_flux`, `momentum_flux`. The factors depend on the case (aspect ratio, $b_u$, $k_\theta$ normalisation), so the references are built from it.


For a purely zonal case use `nky=1`. The `kxmax` value sets the largest
radial wavenumber in a gyaradax box, or the single radial wavenumber in a
GENE or CGYRO test. In the GENE slab model, `q` sets the parallel scale
`parscale` in reference-length units. The CGYRO writer maps a single zonal
Miller mode to `ZF_TEST_MODE=1`. GKW mode boxes retain a nonzero binormal
mode to set the spacing in the radial direction.

## Units

Each code's normalisation is a {class}`~gyaradax.interop.units.Reference`: its reference length, velocity and field in gyaradax units, the binormal factor and the flux-surface factor of its fluxes. All factors below are "gyaradax value = factor x code value". They use $\epsilon = r/R$, $\mathrm{RMAJ} = R/a$ (CGYRO `RMAJ`, GX `Rmaj`), $b_u = B_\mathrm{unit}/B_\mathrm{ref}$ and $k_\mathrm{fac} = 2\pi\epsilon\,k_{\theta,\mathrm{norm}}/q$ from gyaradax's own geometry ($k_\theta\rho = k_\mathrm{fac}\,k_y\rho$ at the outboard midplane; $k_\mathrm{fac} = 1$ and $b_u = 1$ for s-alpha).

### References

| | GKW, gyaradax | CGYRO | GENE | GX |
|---|---|---|---|---|
| length | $R$ | $a = R / \mathrm{RMAJ}$ | $R$ (`major_R = 1`) | $a = R / \mathrm{Rmaj}$ |
| velocity | $v_{th} = \sqrt{2T/m}$ | $c_s = \sqrt{T/m}$ | $c_\mathrm{ref} = \sqrt{T/m}$ | $v_t = \sqrt{T/m}$ |
| field | $B_\mathrm{ref} = B_t(R)$ | $B_\mathrm{unit} = b_u B_\mathrm{ref}$ | $B_t(R)$ | $B_t(R_\mathrm{geo})$, $R_\mathrm{geo} = \mathrm{Rmaj}$ |
| gyroradius | $\rho = m v_{th}/(eB_\mathrm{ref})$ | $\rho_s = m c_s/(eB_\mathrm{unit})$ | $\rho_\mathrm{ref} = m c_\mathrm{ref}/(eB_\mathrm{ref})$ | $\rho = m v_t/(eB_\mathrm{ref})$ |
| $\rho_*$ | $\rho/R$ | $\rho_s/a$ (`RHO`) | $\rho_\mathrm{ref}/R$ | $\rho/a$ |
| binormal $k$ | $k_\theta\rho$ at $\theta = 0$ | `KY` $= k_y\rho_s$, $k_y = nq/r$ | `kymin` $= k_y\rho_\mathrm{ref}$, $k_y = n/C_y$ | GS2 $k_y\rho$ |
| gradients | $R/L$ | $a/L$ (`DLNTDR`, `DLNNDR`) | $R/L$ (`omt`, `omn`) | $a/L$ (`tprim`, `fprim`) |

The binormal rows come from the codes: GENE's Miller module sets $C_y = d\psi/dr = r b_u/q$ and its circular and s-alpha modules $C_y = r/q$ (`miller_geometry.F90`, `geometry.F90`); GX follows GS2. GX divides its fluxes by $\langle\lvert\nabla x\rvert\rangle$ (`geometry.cu`, `flux_fac`), the other codes do not.

### Factors

The second column of each code gives the value on the Cyclone surface of the validation cases (circular Miller, $\epsilon = 0.18$, $q = 1.4$, $\hat s = 0.8$, $\mathrm{RMAJ} = 2.778$: $b_u = 1.0166$, $k_\mathrm{fac} = 0.8407$).

| gyaradax quantity | CGYRO | Cyclone | GENE | Cyclone | GX | Cyclone |
|---|---|---|---|---|---|---|
| $k_\theta\rho$ | $\sqrt2\,b_u k_\mathrm{fac}$ x `KY` | 1.2087 | $\sqrt2\,b_u k_\mathrm{fac}$ (Miller), $\sqrt2\,k_\mathrm{fac}$ (circular, s-alpha) | 1.2087 | $\sqrt2\,b_u k_\mathrm{fac}$ | 1.2087 |
| $k_x\rho$, $k_\perp\rho$ | $\sqrt2\,b_u$ | 1.4377 | $\sqrt2$ | 1.4142 | $\sqrt2$ | 1.4142 |
| $\rho_*$ | $\sqrt2\,b_u/\mathrm{RMAJ}$ | 0.5176 | $\sqrt2$ | 1.4142 | $\sqrt2/\mathrm{Rmaj}$ | 0.5091 |
| time | $\sqrt2/\mathrm{RMAJ}$ | 0.5091 | $\sqrt2$ | 1.4142 | $\sqrt2/\mathrm{Rmaj}$ | 0.5091 |
| $\gamma$, $\omega$ | $\mathrm{RMAJ}/\sqrt2$ | 1.9642 | $1/\sqrt2$ | 0.7071 | $\mathrm{Rmaj}/\sqrt2$ | 1.9642 |
| sign of $\omega$ | $-$ | | + | | + | |
| particle, heat flux | $\mathrm{RMAJ}^2/(2\sqrt2\,b_u^2)$ | 2.6397 | $1/(2\sqrt2)$ | 0.3536 | $\mathrm{Rmaj}^2\langle\lvert\nabla x\rvert\rangle/(2\sqrt2)$ | 2.7280 |
| $R/L_T$, $R/L_n$ | $\mathrm{RMAJ}$ | 2.778 | 1 | 1 | $\mathrm{Rmaj}$ | 2.778 |
| $\beta$ | $b_u^2$ x `BETAE_UNIT` ($n_e = T_e = 1$) | 1.0335 | 1 | 1 | 1 | 1 |
| $\beta'$ | $-\mathrm{RMAJ}\,b_u^2$ x $\beta_*$ | -2.871 | $-$`dpdx_pm` | -1 | $\mathrm{Rmaj}$ x `betaprim` | 2.778 |

GKW's factors are all 1. The momentum flux factor is defined the same way in {class}`~gyaradax.interop.units.Reference` but has not been checked against a run. gyaradax and GKW write fluxes per species in the species' own density and temperature; the readers multiply them out, so {class}`~gyaradax.interop.quantities.Integrated` holds fluxes in reference units for every code.

GKW uses `control.meth = 2` for RK4 and reads the dissipation scaling from `linear_term_switches.idisp`. The interop adapter maps positive `idisp` values 1 and 2. Negative values select a different derivative order in GKW. GKW has no mapping for gyaradax's conservative parallel dissipation.

### Worked example

The growth rate of the linear Cyclone case at GX $k_y = 0.3$, as each code prints it and converted:

| Code | Printed $k$ | Printed $\gamma$, $\omega$ | Factor | $k_\theta\rho$ | $\gamma$, $\omega$ [$v_{th}/R$] |
|---|---|---|---|---|---|
| GKW | 0.3626 | 0.2475, 0.4286 | 1 | 0.3626 | 0.2475, 0.4286 |
| CGYRO | `KY = 0.3` | 0.1251, -0.2167 [$c_s/a$] | 1.9642, $-1.9642$ | 0.3626 | 0.2458, 0.4256 |
| GENE | `kymin = 0.3` | 0.348, 0.601 [$c_\mathrm{ref}/R$] | 0.7071 | 0.3626 | 0.2461, 0.4250 |
| GX | `ky = 0.3` | 0.1259, 0.2155 [$v_t/a$] | 1.9642 | 0.3626 | 0.2472, 0.4232 |

The same with the package:

```python
from gyaradax.interop import GKW, convert, get

cgyro, gx = get("cgyro"), get("gx")

case = gx.read_input("itg_miller_adiabatic_electrons.in")
ref = cgyro.reference(case)
convert(0.12514, ref, GKW, "rate")        # 0.2458
convert(-0.21668, ref, GKW, "frequency")  # 0.4256
convert(0.3, ref, GKW, "ky")              # 0.3626
```

The minor radius $a$ is not part of a local gyaradax case. Writers take $r/a$ as an argument (`rmin` for CGYRO, `rhoc` for GX, default 0.5); it changes the numbers in the deck, not the physics.

For CGYRO, `NU_EE` is an electron self-collision rate in CGYRO time units. The case stores the common collision prefactor before applying the species density, charge, temperature and mass factors. CGYRO sets the reference rate using the electron state, while GKW and gyaradax use their own Coulomb-log ratios for other pairs. When writing a GKW deck with `freq_override`, interop moves the first ion to the front of the species list and requires that ion to have charge +1, as GKW uses the first species as its collision reference. CGYRO and GENE interop require all collision terms and conservation options enabled. Set `mass_conserve`, `mom_conservation` and `ene_conservation` to true explicitly when translating from a gyaradax or GKW case, as those three switches default to false.

## Grids

| gyaradax | GKW | CGYRO | GENE | GX |
|---|---|---|---|---|
| `ns` over `2 nperiod - 1` turns | same | `N_THETA = ns/(2 nperiod - 1)` | `nz0 = ns`, `n_pol = 2 nperiod - 1` | `ntheta = ns/(2 nperiod - 1)`, `nperiod` |
| `nkx`, `ikxspace` | `nx`, `ikxspace` | `N_RADIAL = max(2, nkx (2 nperiod - 1) - 1)`, `BOX_SIZE = ikxspace` | `nx0 = nkx`, `nexc = (2 nperiod - 1) ikxspace` | `nkx`, `jtwist = (2 nperiod - 1) ikxspace` |
| `nky` (ky = 0 included), `krhomax` | `nmod`, `krhomax` | `N_TOROIDAL`, `KY` | `nky0` (linear: `nky - 1`), `kymin` | `nky`, `y0` |
| `nvpar`, `vpar_max` | `n_vpar_grid`, `vpmax` | `N_XI = nvpar/2`, `E_MAX = vpar_max^2` | `nv0`, `lv` | `nhermite = nvpar` |
| `nmu` | `n_mu_grid`, `mumax = vpar_max^2/2` | `N_ENERGY = nmu` | `nw0`, `lw = vpar_max^2` | `nlaguerre = nmu` |

Only GKW's grid is the same as gyaradax's. The other velocity grids are different discretisations (CGYRO: Legendre in pitch angle and a polynomial basis in energy; GENE: equidistant $v_\parallel$ and Gauss-Laguerre $\mu$; GX: Hermite-Laguerre moments), so the counts are a starting point and each code needs its own convergence check. GKW's $\mu$ grid ends at $v_\perp = \sqrt{2\,\mathrm{mumax}}$ and gyaradax's at `vpar_max`, so the GKW writer sets `mumax = vpar_max^2 / 2`; gyaradax ignores `mumax` when it reads an `input.dat`, so the reader refuses other values.

The run-directory loader, `gyaradax convert` and the GKW adapter all read `&linear_term_switches.idisp`. They take `adiabatic_electrons` from `&spcgeneral`, then `&gridsize`, and default to kinetic electrons. When a deck disables all three normalization switches, gyaradax leaves linear amplitudes unscaled while keeping the growth-rate window. When normalization is active, gyaradax uses its per-ky rule. This can differ from global or single-mode-exclusion normalization in GKW.

The GKW reader keeps all kinetic ions even if the adiabatic electron appears between them. The 5D gyaradax solver accepts only one kinetic ion with adiabatic electrons.

The GKW and gyaradax readers preserve additional collision partners in `Case.collisions["background"]`. The gyaradax writer includes these arrays in YAML. GKW and CGYRO can write a list matching the kinetic species plus one adiabatic electron with the configured temperature and density. Both preserve its mass. GENE uses an implicit adiabatic response and accepts only the default electron mass for this mapping. The writers reject additional or mismatched partners.

## Coverage

| | GKW | CGYRO | GENE | GX |
|---|---|---|---|---|
| geometry | circ, s-alpha, Miller | Miller | circular, s-alpha, Miller (no elevation) | s-alpha, Miller (no squareness, no elevation) |
| adiabatic electrons with $T_e \ne T_i$ | yes | yes | no (GENE takes $T_e$ of the first species) | yes (`tau_fac`) |
| $\beta$, $A_\parallel$, $B_\parallel$ | yes | yes (`N_FIELD`) | yes ($A_\parallel$ whenever $\beta > 0$) | yes (`fapar`, `fbpar`) |
| $\beta'$ in the equilibrium | `gradp_type: beta_prime` | always (`BETA_STAR_SCALE`) | `amhd` | always |
| collisions (`freq_override`) | yes | full Sugama | Landau with Xu-Rosenbluth conservation | no |
| orientation | `signB`, `signJ` | `IPCCW`, `BTCCW` | `sign_Ip_CW`, `sign_Bt_CW` | default only |
| several ion species, impurities | yes | yes | yes | yes |
| rotation, flow shear | no | no (refused) | no (refused) | no (refused) |

The gyaradax deck preserves each kinetic species' density in `physics.de`. Distributions use the local species density as their unit, and charge, current and pressure moments carry that density explicitly.

`geometry.gradp_type: beta_prime` makes gyaradax's Miller equilibrium take `physics.betaprime`, as GKW's `gradp_type = 'beta_prime'`. CGYRO and GX always put $\beta'$ into their equilibrium, so their writers need it.

## Relation to pyrokinetics

[pyrokinetics](https://github.com/pyro-kinetics/pyrokinetics) (Patel et al., JOSS 9, 5866 (2024), [doi:10.21105/joss.05866](https://doi.org/10.21105/joss.05866); LGPL-3.0-or-later) reads and writes the same codes and converts between their normalisations. `gyaradax.interop` does not import it and contains no code from it: the key names of each code's input come from that code's documentation and source, and the unit factors from the codes' sources as cited above. pyrokinetics 0.9.1 was measured on these cases and is used in the tests as an optional, independent reader of the decks written here (it agrees on geometry, gradients, $b_u$ and $k_y$). It is not used to write the decks, because on gyaradax cases it:

- drops adiabatic electrons when it reads a GKW input, so $T_e/T_i$ and $n_e$ are lost;
- cannot write CGYRO, GENE or GX from a GKW input without physical reference values (the aspect ratio has to be set by hand) and cannot write GKW without a `&collisions` namelist;
- fails to write GENE without an electron species;
- reads absent `signb`/`signj` in GKW as $-1$, while GKW's default is $+1$ (`geom.f90`), so the orientation of a default deck flips;
- reads GKW's `circ` geometry as Miller ($\kappa = 1$), which is a different model, and has no s-alpha for GKW;
- maps grids notionally (CGYRO `N_XI` from GKW `n_mu_grid`, `N_ENERGY` from `n_vpar_grid / 2`, `N_RADIAL` left at its template value).
