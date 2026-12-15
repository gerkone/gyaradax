# Choosing an SBP upwind strength offline

The [characteristic operator](../numerics/sbp-upwind.md) removes total free energy at a known rate. Its sign alone cannot determine a coefficient. We choose the **smallest tested strength** that passes a linear stability screen, limits excess short-wave energy and preserves both waves and transport. The result applies to a particular set of tests, physical parameters and tolerances. An empty feasible set is a valid result. No production parameter is set by this script.

## Scale and stability

The fourth-order central interior has modified wavenumber $4\sin\theta/3-\sin(2\theta)/6$. Its first stationary point $\theta_c=2\arcsin[(3/8)^{1/4}]$ marks the start of reversed group velocity. This is a fixed diagnostic cutoff. The actual derivative includes the SBP [linked rows](../numerics/index.md#sbp-linked-interfaces). For a periodic block, the scalar diagnostic reports the largest SBP-norm gain from the span of sampled high Fourier modes after ten cell crossings, and the fractional energy lost by the fundamental. The ten-crossing time does **not** enter the selection.

The driven screen uses [K4](waves.md) at $k_y=0.5$ and $2.4$ times its continuum marginal drive for the fundamental. In the undamped SBP derivative we find the smallest positive effective wavenumber whose eigenvector has more than half its Fourier power above the cutoff. The ideal wave at the dominant high harmonic is stable for the grids and drive used here. Its discrete counterpart can grow because the effective wavenumber is much smaller. We exclude the stationary kernel and track this specific false branch. The result cannot certify stability of every branch in a torus.

For the periodic electrostatic slab the charge moment at each parallel velocity closes exactly. Put $E=v^2+2\mu$, $\ell=2-\Gamma_0(k_y^2/2)$ and

$$
w_{v\mu}=\Delta v\,w_\mu F_M J_0^2/\ell,\quad
q_v^2=\sum_\mu w_{v\mu},\quad
b_v=i k_y(R/L_T)\sum_\mu w_{v\mu}(E-3/2)/q_v .
$$

Here $w_\mu$ includes the perpendicular integration measure. Divide the charge moment by $q_v$ so the potential is its dot product with $q$. The energy matrix is $H=I+qq^T$. Let $U$ diagonalize $H^{1/2}\operatorname{diag}(v)H^{1/2}$ with speeds $c_j$. In these coordinates $a^T=q^TH^{-1/2}U$ reads the field and $b'=U^TH^{1/2}b$ drives it. The other magnetic-moment directions can be forced but never feed charge back into these equations.

With dimensionless cell matrices $D,R$ in SBP norm coordinates, eliminate the characteristic amplitudes. An eigenvalue $\lambda$ makes the following field response singular.

$$
I-\sum_j a_j b'_j
\left[\lambda I+\frac{N_s}{2\pi}
(c_j D+\epsilon |c_j| R)\right]^{-1}.
$$

Solve on the imaginary axis for frequency and strength in each reflection parity. For a fixed target $u$ and field matrix $A$, solve $A x=z u$ with $u^*x=1$. The scalar $z$ equals the inverse projected resolvent where $A$ is invertible. This bordered system stays regular at a simple pole when both left and right null vectors overlap the target. Reject a large singular residual, low spatial overlap, loss of high-band identity, or failure to change from growth to decay at $\pm5\%$ around the crossing. Use the larger of the two thresholds as a lower bound. This extrapolates the local crossing to higher strengths. The independent RK4 check lifts the predicted field-coupled eigenvector to the simulation grid and compares the full complex potential after half a time unit.

The threshold depends on the linked derivative. With the skew links at 24 parallel cells, 128 velocities and 32 magnetic moments, the two K4 crossings are 0.0939673 and 0.0937420. Recompute the screen when changing the link or grid. These slab crossings alone do not set a turbulent dissipation strength.

## Turbulence and resolved waves

The nonlinear run uses kinetic ions with adiabatic electrons in Cyclone $s$–$\alpha$ geometry, $q=1.4$, $\hat s=0.78$, $r/R=0.19$, $R/L_T=6.9$ and $R/L_n=2.2$. The fixed perpendicular and velocity grid has $(N_x,N_y,N_v,N_\mu)=(15,8,12,6)$, maximum $k_\theta\rho=0.7$, three radial cells per fundamental twist, and velocity cutoff 3. Velocity and perpendicular damping stay at 0.2 and 0.1 respectively. Use the same Maxwellian cosine initial condition, amplitude 0.01, FP64 RK4 step 0.02 and diagnostics every 25 steps. These deliberately small runs isolate parallel refinement. Perpendicular, velocity and long-time convergence need separate checks.

For $k_y>0$, write the local response $H=I+u v^T$ using the gyroaveraged Maxwellian column and charge row divided by the polarization diagonal. Form $z=(NM)^{1/2}H^{1/2}f$ with $H^{1/2}=I+uv^T/(1+\sqrt{1+v^Tu})$. The code verifies $\|z\|^2=\operatorname{Re}(f^*NMHf)$ with the positive-$k_y$ multiplicity canceling the energy factor $1/2$. Zonal energy is recorded separately.

Concatenate the radial blocks in twist-and-shift order. On each open chain of $B$ blocks, form the SBP-weighted cell-centred cosine basis in increasing frequency order by QR. This uses even continuation at the two outer ends. The frequency coordinate is $j/B$ half-waves per block. The orthogonal complement of the low span gives the high projector $P$. The measured budget is

$$
\dot W_H=2\operatorname{Re}\langle Pz,\dot z\rangle
        =L_H+T_H-\epsilon D_H .
$$

Here $L_H$ contains all linear terms except volume upwinding, including open face work. $T_H$ is the nonlinear bracket. $D_H$ measures unit upwinding on the same state and can have either sign. Dividing the mean input by the mean sink in a stationary simulation mostly recovers the coefficient already used. An independent reference is needed to diagnose a pileup.

Compare the ratio of mean band energy to mean nonzonal energy with its counterpart on the finer grid over the **same physical band** $N_s\theta_c/\pi\le j/B<N_s$. Require the entire band to fall below the reference cutoff. This comparison limits excess energy. It permits depletion inside the suspect band. Check for continued accumulation by regressing successive block fractions against normalized block index. Reject a positive lower one-sided 95% slope limit. This screen can miss slow drifts. Independently compare mean ion heat flux and the frequency and growth-rate shifts of K4, E2 at $\beta=10$, and E4 relative to undamped controls on the same grid. Normalize each shift by the absolute theory value, using the damping magnitude for aperiodic E2 frequency. The wave test isolates added damping. It does not bound total solver error.

The exploratory tolerances are 25% excess band fraction, 20% heat flux deviation and 10% wave shifts. These are explicit choices. Rerun selection with different tolerances to test sensitivity. The default sampling interval $80<t\le240$ gives eight contiguous 20-unit blocks. The CSV gives batch standard errors, first and last half means and approximate pointwise 90% intervals for each ratio using a log delta method and Student quantile. The intervals assume effectively independent blocks and independent runs. They do not correct for multiple comparisons, residual transients or systematic reference error. Check block length and reference sensitivity. A point minimum is provisional. The more stringent minimum requires the intervals to lie inside the respective limits.

## Reproduction

Run in the project environment with the repository on PYTHONPATH. Replace OUT with a scratch directory. On GPU select one assigned device per process and keep the CPU backend available. Commands for different grids can run independently. Use a separate output directory for each turbulence model and revision. The wave scan saves a manifest and trace for each point. Selection re-scores those traces and verifies their checksums and source revision. Regenerate any wave archives that lack manifests.

~~~bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
OUT=/path/to/results
JAX_PLATFORMS=cpu python -m workflows.sbp.minimum "$OUT/slab1024.json" --nv 1024 --mu 256
JAX_PLATFORMS=cpu python -m workflows.sbp.minimum "$OUT/check.json" --ns 12 24 36 --nv 128 --mu 32 --rk4
for n in 12 18 24 36 48 72
do
    for wave in K4 E2-high E4
    do
        python -m workflows.sbp.calibrate waves "$OUT/waves" --ns "$n" --wave "$wave"
    done
done
for n in 12 18 24 36 48
do
    python -m workflows.sbp.transport "$OUT/cbc" --ns "$n"
done
python -m workflows.sbp.transport "$OUT/cbc" --ns 96 --strengths 0.3
python -m workflows.sbp.transport "$OUT/cbc" --ns 72 --strengths 0.1 0.3 0.6
python -m workflows.sbp.calibrate select "$OUT" "$OUT/slab1024.json"
python -m workflows.sbp.calibrate select "$OUT" "$OUT/slab1024.json" --ref-n 72 --grids 12 18 24 36 --name ref72
~~~

The follow-up scan resolves the gap between 0.05 and 0.1 at 24, 36 and 48 cells, and checks 0.125 at 18 cells. Selection requires every listed nonlinear trace and the corresponding three wave results.

~~~bash
for n in 18 24 36 48
do
    e=0.075
    if [ "$n" = 18 ]; then e=0.125; fi
    python -m workflows.sbp.transport "$OUT/cbc" --ns "$n" --strengths "$e"
    for wave in K4 E2-high E4
    do
        python -m workflows.sbp.calibrate waves "$OUT/waves" --ns "$n" --wave "$wave" --strengths "$e"
    done
done
python -m workflows.sbp.calibrate select "$OUT" "$OUT/slab1024.json" --extra 18 .125 --extra 24 .075 --extra 36 .075 --extra 48 .075 --name refined
~~~

Each nonlinear NPZ includes the frequency coordinates, time-dependent spectrum, projected powers, transport, zonal energy and nonlinear timestep limit. The selector writes selection.csv and selection.json. The latter lists all feasible tested strengths, including disconnected sets. Use the selected coefficient as disp_par with sbp_damping set to upwind and parallel_closure set to sbp_4_2_linked only after checking applicability to the intended model.

## Paired phase-space refinement

Before varying the damping strength, run independent phase realizations on matched grids. Each seed gives independent uniform phases on the same nonzonal Fourier modes $-7\le i_x\le7$, $1\le i_y\le7$, with the Maxwellian cosine envelope above. All other modes start at zero. This preserves the initial physical spectrum and perturbation amplitude when the perpendicular cutoff increases. The perpendicular box and velocity cutoff stay fixed. Chains with the same number of blocks share a single weighted cosine basis.

For example, the following pair changes only the parallel velocity mesh. Use a fresh output directory for each experiment. The solver publishes intermediate snapshots atomically. Partial runs cannot enter the comparison.

~~~bash
for nv in 32 48
do
    python -m workflows.sbp.transport "$OUT/x63-y32-v${nv}-m16-dt0.01" \
        --ns 24 --grid 63 32 "$nv" 16 --strengths 0.1 --seeds 11 23 37 \
        --dt 0.01 --stride 50 --samples 960
done
python -m workflows.sbp.refinement \
    "$OUT/x63-y32-v32-m16-dt0.01" "$OUT/x63-y32-v48-m16-dt0.01" "$OUT/velocity.json"
~~~

Repeat with one change at a time for magnetic moment, parallel cells, perpendicular resolution and timestep. Supply both cell counts with `--ns 24 48` when comparing parallel grids. Halving the timestep requires doubling the stride. Compare strengths using `--strengths 0.1 0.2` only after phase-space refinement. The comparison rejects simultaneous changes. Increasing the perpendicular cutoff also changes the length of open field line chains, so that comparison includes the effect of the new endpoints.

Each run lasts to $t=480$. For $160<t\le480$, report eight 40-unit block means per seed to inspect drift and intermittency. Repeat with `--start 240 --blocks 6` for sensitivity. Check ion heat flux, total nonzonal free energy, energy in the first grid's physical short-wave band and its fraction of nonzonal energy. The last quantity is a ratio of time averages within each seed. The test compares the means of those seed fractions. For parallel refinement the finer grid should resolve the entire band ($N_{s,1}\le N_{s,2}\theta_c/\pi$) before treating it as a reference.

For paired seed values $X_i,Y_i$ and relative tolerance $d$, form $X_i-(1-d)Y_i$ and $(1+d)Y_i-X_i$. Both one-sided 95% Student lower bounds on their respective means must be positive for equivalence. Use $d=0.20$ for heat and nonzonal energy and $0.25$ for both band metrics. These are exploratory margins. The independent units are paired seeds. With three pairs the approximation relies strongly on normality of the paired contrasts. Failure to show equivalence can reflect sampling noise. Even a pass requires checking stationarity, refinement in the other dimensions and sensitivity to the time window before interpreting a coefficient.
