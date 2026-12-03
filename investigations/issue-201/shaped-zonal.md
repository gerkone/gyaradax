# Stationary zonal moment on the Z3 Miller surfaces

With the constrained collisionless transport and curvature damping, the normalized zonal moment stays within $5.7\times10^{-15}$ of launch through time 150 on all five PR 43 Z3 base grids. The launch-normalized potential averaged over 80–150 agrees with a separate stationary orbit calculation to within 0.64%. Each run has $q=1.4$, $\epsilon=0.1$, $k_r\rho_{\rm thi}=0.01$, shear 0.1592, zero triangularity, and adiabatic electrons. The base grid has 128 parallel cells, 128 parallel velocities, 16 magnetic moments and velocity cutoff 3. The launch is proportional to the Maxwellian at each nonzero radial harmonic. Its overall complex amplitude cancels on normalization. Parallel damping is 0.01. [Scores](results/shaped-zonal.csv) · [Traces and operator checks](/system/user/publicwork/volkmann/issue201-shaped-z3.wo495uRX)

| Elongation | Mean potential, corrected Z3 deck | Stationary orbit calculation |
|---:|---:|---:|
| 1.0 | 0.082954 | 0.082893 |
| 1.5 | 0.127896 | 0.127085 |
| 2.0 | 0.181621 | 0.180692 |
| 2.5 | 0.239607 | 0.238380 |
| 3.0 | 0.297355 | 0.295862 |

## Derivation

Write the orbit derivative as $L=-Fv\partial_s+\mu B G_m\partial_v$, where $F$ and $G_m$ are the solver's `ffun` and `gfun`. On this grid $G_m=F B'/B$, so $E=v^2+2\mu B$ is constant and $L(v/B)=(v^2+\mu B)G_m/B$. Axisymmetric toroidal momentum gives the radial excursion $Cv/B$ with a surface constant $C$. Its sign and units follow from $BD^x=C G_m$ using the solver's radial drift coefficient. The implementation determines $C$ from this identity, checks the residual over the entire surface, and includes the shaped radial metric in $J=J_0(k_r\sqrt{2\mu g^{xx}/B})$. These quantities are computed before time evolution. [Moment construction](scripts/zonal_orbit_moment.py)

For each $(E,\mu)$ set $\delta=k_r C v/B$. The stationary energy-conjugate column is

$$
 b=F_M e^{i\delta}\frac{\oint J e^{-i\delta}\,dt}{\oint dt},
 \qquad dt=\frac{|ds|}{|Fv|}.
$$

Since $FB$ is constant in the Miller coordinate, the quadrature weight is proportional to $B|ds|/|v|$. Passing orbits retain the sign of $v$. A trapped orbit samples both signs between its mirror points, so the exponential inside the average becomes a cosine. The solver interpolates the even surface profiles in $-\cos(2\pi s)$ and finds the turning point from $B=E/(2\mu)$. The regression test independently integrates streaming, mirror acceleration and radial drift through a full orbit for passing and trapped particles travelling in either direction. [Characteristic test](../../tests/unit/test_shaped_zonal_moment.py)

The field solve pulls $b$ back to the stationary distribution $z$. The transport projection removes the component along $z$ on input and output in the free-energy metric. The damping projection removes the curvature of $z$ from the curvature loss. On a velocity- and position-dependent probe, each resulting update has zero dual moment to roundoff. Across both scans and the refinement, the largest normalized errors are $1.7\times10^{-18}$ for transport and $1.9\times10^{-15}$ for damping. Both updates annihilate $z$ separately. This establishes conservation of one field-carrying moment per active radial harmonic for these symmetric, single-well electrostatic cases. [Discrete projections](skew-orbit.md#deriving-a-single-dissipation-form-from-free-energy-and-orbit-invariants)

## Controls and accuracy

At elongation 2, increasing damping to unity on the investigation grid makes the loss visible. With the moment only observed, its maximum relative excursion is 0.16888 and the mean potential is 0.156150. Protecting it on the same grid gives 0.182678. Refining from 48 to 64 parallel cells and from 160 to 320 velocities gives 0.180983, 0.16% above the stationary value. These runs use the gyroaveraged density launch, cutoff 4 and 24 Gauss–Legendre magnetic-moment nodes. The late mean includes residual oscillations. [Individual controls](results/shaped-zonal.csv)

The reference solves stationary quasineutrality in poloidal cosines using a separate 192-cell surface and a Maxwellian energy and pitch integral over all transit and bounce orbits. It uses the launch charge appropriate to each run. Raising energy, pitch, angle and highest harmonic from $(48,512,96,8)$ to $(80,640,128,12)$ changes the gyroaveraged reference by less than $3.3\times10^{-8}$ at elongations 2 and 3. The circular long-wavelength regression returns 0.07041913. The increase of the residual with elongation also follows the shaped-surface theory of Xiao and Catto. [Stationary reference](scripts/zonal_miller_orbit.py) · [Xiao and Catto](https://dspace.mit.edu/entities/publication/6b1fb944-656e-48d7-b13b-14b188061817)

Run both scans, the controls and the scoring script from the repository root.

```bash
export JAX_ENABLE_X64=1 PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false
py=/system/apps/userenv/volkmann/jax_env/bin/python
d=investigations/issue-201/scripts
out=$(mktemp -d /system/user/publicwork/volkmann/issue201-shaped-z3.XXXXXXXX)
for k in 1 1.5 2 2.5 3; do
    "$py" "$d/zonal_reference.py" corrected "z3-k$k" "$out" --z3-deck --step .00625 --end 150 --skew-orbit --orbit-control curvature
    "$py" "$d/zonal_reference.py" corrected "z3-k$k" "$out" --fine --end 150 --skew-orbit --orbit-control curvature
done
"$py" "$d/zonal_reference.py" corrected z3-k2 "$out" --fine --end 150 --skew-orbit --orbit-control observe
"$py" "$d/zonal_reference.py" corrected z3-k2 "$out" --fine --end 150 --skew-orbit --orbit-control curvature --ntheta 64 --nvpar 320
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 "$py" "$d/score_shaped_zonal.py" "$out"
```
