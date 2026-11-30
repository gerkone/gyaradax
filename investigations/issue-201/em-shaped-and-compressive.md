# Shaped and compressive electromagnetic benchmarks

Four collisionless initial-value problems exercise the JAX field solve and RK4 evolution. The 14 runs give 74 passing measurements, including repeated fit windows, field projections and refinements. The analytic references use continuum Maxwellian moments or the leading-order ideal-MHD continuum. The shaped pressure calculation takes the equilibrium metric and radial drift as inputs. The oscillatory Miller reference depends only on the specified elongation, safety factor and Alfvén speed. [Scores, thresholds and grid sizes](results/em-shaped-and-compressive.csv)

## Elongation splits the Alfvén continuum

Use periodic Miller flux surfaces with $q=1$, $\epsilon=0.002$, zero shear and triangularity, $k_y=0$, $k_x\rho_{\rm ref}=0.05$, and $\beta_i=m_e/m_i=2.7244\times10^{-4}$. Launch an electron-current harmonic $v_\parallel F_M\exp(i\theta)$ in mixed $g$, with $\theta=2\pi s$. Geometry, trapping and radial drift remain active. In the cylindrical long-wavelength limit the radial metric of concentric ellipses is proportional to $1+e\cos(2\theta)$, where $e=(\kappa^2-1)/(\kappa^2+1)$. The ideal shear-Alfvén Rayleigh quotient is the integral of this metric times $|\partial_\theta\phi|^2$ divided by its integral times $|\phi|^2$. On the degenerate $m=\pm1$ subspace the cosine and sine give squared frequencies $(1\mp e/2)/(1\pm e/2)$. Keeping the terms controlled to first order predicts $\hat\omega_\pm=1\pm e/2$, with $\hat\omega=\omega qR_0/v_A$. This is the local axisymmetric continuum splitting. [Oliver et al., section IV](https://scipub.euro-fusion.org/wp-content/uploads/eurofusion/WPJET1PR1618347_accepted_merged.pdf)

| Miller elongation | Predicted lower, upper | Measured lower, upper from $\phi$ | Measured gap |
|---:|---:|---:|---:|
| 1.0 | 1.00000, 1.00000 | 1.00026, 1.00090 | 0.00064 |
| 1.1 | 0.95249, 1.04751 | 0.95331, 1.04892 | 0.09561 |
| 1.2 | 0.90984, 1.09016 | 0.91150, 1.09356 | 0.18206 |
| 1.2 refined | 0.90984, 1.09016 | 0.91147, 1.09356 | 0.18209 |

Both magnetic fields are enabled in this table. Cycle counts use positive-going zero crossings after $t=0.12$ of the sine and cosine projections. The two branches exchange parity between $\phi$ and $A_\parallel$. Each frequency has absolute tolerance 0.01 in the stated units. The gap tolerance is 5% of the predicted gap, with an absolute floor of 0.002 for the circular control. The leading-order theory allows higher-order shaping, gyrokinetic and finite-aspect-ratio corrections. Its score covers frequency only.

The experimental centered stencil uses the $A_\parallel$-only charge weight. At $\kappa=1.2$ on the fine grid, switching it on changes the two potential frequencies from 0.911467 and 1.093556 to 0.911474 and 1.093559. Across the eight nominal periods the maximum complex trace differences are 0.45% of peak in $\phi$ and 0.43% in $A_\parallel$. The matched control has parallel artificial dissipation disabled. These runs bound the stencil's effect on this periodic wave. The open ends on deck 3559 and nonlinear transport require their own tests.

## Magnetic pressure on a finite-aspect-ratio Miller surface

Use $\kappa=1.6$, triangularity 0.3, $\epsilon=0.16$, $k_x\rho_{\rm ref}=0.7$, and $\beta_i=1$. Two kinetic species of equal mass, temperature and density and opposite charge receive the same $g=F_M h$, $h=\exp(i\theta)$. The symmetry sets the initial charge and current to zero while both perpendicular pressures add. All three fields evolve. This supplies a local analytic check where magnetic compression has an order-one effect.

Let $a=k_x^2|\nabla r|^2/(2B^2)$, $G(a)=\exp(-a)I_0(a)$ and $H=-G'$. With code-normalized $B$, perpendicular pressure balance gives the initial magnetic harmonic

$$b_0=-\frac{\beta_i h\exp(-a/2)}{B(1+2\beta_i H/B^2)}.$$

At launch the streaming, mirror and parallel field forces are odd in $v_\parallel$ in the initial charge moment. The radial drift $k_x D_r(v_\parallel^2+B\mu)/Z$ produces the initial potential slope. Integrating the density and magnetic terms over the Maxwellian gives

$$
\dot\phi(0)=\frac{-i k_x D_r}{1-G}\left[
h\exp(-a/2)(1-a/4)+\frac{b_0}{2B}(3H-a G'')\right].
$$

For example, the magnetic term follows by differentiating the Maxwellian moment of $J_0^2$ with respect to $a$. The predictions use the local equilibrium $B$, radial metric and $D_r$, independently of the solver's velocity nodes, precomputed field weights and parallel stencils. The measured slope uses three RK4 samples spaced by 0.001. The error is the maximum complex profile difference divided by the peak reference amplitude, with a 1% tolerance. The magnetic profile error drops from 0.0030% to 0.00094% on refinement. The potential-slope error drops from 0.307% to 0.172%. Dropping the $b_0$ term gives a discrepancy of 77.8% of the measured peak slope on the fine grid. This benchmark checks the initial response at finite shaping.

## Uniform-slab poles and polarization

The Cartesian geometry has $B=1$ and $k_\parallel=1$. The kinetic Alfvén case uses kinetic deuterium and electrons at $m_e/m_i=2.7244\times10^{-4}$, $T_i=T_e$, $k_\perp\rho_{\rm ref}=1$, and $\beta_i=0.02$. The reference is the positive-frequency root of the three-field Maxwellian dispersion matrix, with its null vector setting the complex field ratios. In code units its variables are $(\phi,-2\omega A_\parallel/k_\parallel,\delta B_\parallel)$. A common matrix-pencil fit to the three complex field projections selects the positive-frequency pole with the largest $A_\parallel$ residue. Fit windows are $[0.55,3.5]$ and $[0.8,3.3]$, with ranks eight and six. Both end before the electron fundamental recurrence, $t\approx4.42$ even on the coarser grid. [Howes et al., equations 41–46 and C15](https://arxiv.org/abs/astro-ph/0511812)

| Observable | Theory | Refined measurement | Relative tolerance |
|---|---:|---:|---:|
| Frequency | 9.65267 | 9.64874 | 1% |
| Damping | −0.363878 | −0.362806 | 5% |
| $A_\parallel/\phi$ | 0.069398 − 0.002614i | 0.069372 − 0.002607i | 2% |
| $\delta B_\parallel/\phi$ | 0.0085543 + 0.0000189i | 0.0085441 + 0.0000189i | 2% |

For the pure compressive slab check use the equal-mass pressure launch above at $k_\perp\rho_{\rm ref}=0.7$. Charge symmetry decouples the magnetic pole. Writing $\omega=-i\eta$, the dispersion reduces to $2\beta_i H\sqrt\pi\,\eta\,\mathrm{erfcx}(-\eta)=1$. The predicted magnetic amplitude at launch is −0.3692763 and the damping rate is −0.2841464. Refinement gives −0.3692739 and −0.2841438. We score the signed initial harmonic and log-amplitude slopes on $[6,18]$ and $[8,18]$, each to 1% relative tolerance. [Howes et al., appendix C](https://arxiv.org/abs/astro-ph/0511812)

## Reproduction

Run from the repository root with the Gyaradax environment. The 14 scored field histories are in the [lab archive](/system/user/publicwork/volkmann/issue201-miller-compression-20261130/scored). The full-field cases use the checkout's JAX solver at investigation base `86fc11b`. The `apar-centered` option applies the investigation stencil to physical $f$ at every RK4 stage. Benchmark thresholds were set during benchmark development. The scorer exits nonzero if any supplied measurement fails. [RK4 driver](scripts/em_geometry_benchmark.py) · [Independent analytic scorer](scripts/em_geometry_score.py)

```bash
export PYTHONPATH="$PWD" JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_cpu_max_isa=SSE4_2 OPENBLAS_NUM_THREADS=1
py=/system/apps/userenv/volkmann/gyaradax_env/bin/python
scripts=investigations/issue-201/scripts
out=$(mktemp -d /system/user/publicwork/volkmann/issue201-em-check.XXXXXXXX)
for k in 1 1.1 1.2; do
    "$py" "$scripts/em_geometry_benchmark.py" miller "$out/miller-$k.npz" --kappa "$k"
done
"$py" "$scripts/em_geometry_benchmark.py" miller "$out/miller-1.2-fine.npz" --kappa 1.2 --fine
for resolution in base fine; do
    grid=()
    if [[ $resolution == fine ]]; then grid=(--fine); fi
    for model in apar apar-centered; do
        "$py" "$scripts/em_geometry_benchmark.py" miller "$out/$model-$resolution.npz" \
            --kappa 1.2 --model "$model" "${grid[@]}"
    done
    for wave in compression kinetic-alfven; do
        "$py" "$scripts/em_geometry_benchmark.py" "$wave" "$out/$wave-$resolution.npz" "${grid[@]}"
    done
    "$py" "$scripts/em_geometry_benchmark.py" miller-pressure "$out/pressure-$resolution.npz" \
        --kappa 1.6 "${grid[@]}"
done
"$py" "$scripts/em_geometry_score.py" "$out/scores.csv" "$out"/*.npz
```
