# Candidate orbit correction for the linear cyclic benchmarks

The candidate combines the charge-weighted curvature square with a weighted skew-adjoint orbit operator. In the collisionless circular zonal problem it also protects the field-carrying orbit moment. In the three-turn 3559 problem the skew change moves slow-branch growth by about $+1.5\times10^{-5}$. In the zonal problem it preserves the accuracy previously obtained with the orbit constraint. Both benchmarks expose the candidate through `--skew-orbit`. The first open-chain experiments applied the skew subtraction only to the centered interior block. The [open-line extension](open-orbit-flux.md) now imposes the coupled characteristic flux at both ends.

## Orbit work

Let $M$ be the diagonal positive kinetic quadrature, $f$ the physical distribution, $g$ the evolved distribution and $h=f+U\phi$ the distribution paired with $\dot g$ in free-energy work. Here $U=(Z/T)F_M J_0$ in the benchmark normalization. Write quasineutrality as $P\phi=Qf$ on the active harmonics. Then
$$
\phi[h]=(P+QU)^{-1}Qh,\qquad f[h]=h-U\phi[h].
$$
For 3559 the potential solve in this expression is local and $f$ is recovered from $g$ and $A_\parallel$. For the zonal run $g=f$ and $P$ includes the flux-surface average of the adiabatic electron response. Its inverse after adding $QU$ couples the poloidal cells. The driver uses that full solve inside the adjoint. [3559 field and RHS](scripts/benchmark_3559.py) · [Zonal field and RHS](scripts/zonal_reference.py)

With the signed RHS coefficients of each deck, define
$$
Th=u_\parallel D_s f[h]+c_E D_s(J_0\phi[h])+u_{\rm trap}D_{v_\parallel}f[h].
$$
Both derivatives use the centered fourth-order stencil. The spatial stencil wraps periodically in the zonal case and with the CGYRO phase in 3559. The velocity stencil has zero exterior values. Magnetic drift is evaluated separately. For the unprojected RHS $A$ the change is
$$
S_M=\tfrac12\left(T+M^{-1}T^*M\right),\qquad
A_{\rm new}(g)=A(g)-S_M h(g).
$$
The remaining orbit term satisfies $\operatorname{Re}\,h^*M(T-S_M)h=0$ for every $h$. This removes *all* net orbit work, including any component representing physical flux through the finite velocity cutoff. The [open-line balance](open-orbit-flux.md) retains the outgoing parallel flux. [Weighted adjoint](../../gyaradax/operators/orbit.py) · [Original 3559 work and velocity-face estimates](results/3559-pre-skew-work.csv)

## Circular zonal constraint

Write $Kf=h$, $G=MK$, and $s=K^{-1}b$, where $b$ is the independently computed drift-phase-weighted orbit average for a uniform potential. Let $C=I-s(s^*Gs)^{-1}s^*G$ on each active radial harmonic. For the loss-weighted curvature $B$, write $\Pi_{Bs}$ for the orthogonal projection onto the span of $Bs$. The actual zonal update is
$$
\dot f=C(A_{\rm phys}-S_M K)Cf
       -G^{-1}B^*(I-\Pi_{Bs})Bf.
$$
Here $A_{\rm phys}$ is the undamped generator including magnetic drift. The two-sided projection preserves the stationary state and its dual moment. The separate curvature term also annihilates $s$ and dissipates exactly $\|(I-\Pi_{Bs})Bf\|^2$ in free energy. In 3559 the linear block has a single nonzonal harmonic and the charge-weighted square acts without this zonal projection. [Curvature derivation](#deriving-a-single-dissipation-form-from-free-energy-and-orbit-invariants) · [Circular orbit integral](scripts/zonal_orbit_moment.py)

## Measurements

For the matched cyclic 3559 slow mode, $\gamma+i\omega$ denotes the complex eigenvalue in GKW time units.

| Cells per turn | Original $\gamma$ | Skew $\gamma$ | Original $\omega$ | Skew $\omega$ | Skew relative RHS residual |
|---:|---:|---:|---:|---:|---:|
| 32 | 0.14229501 | 0.14231007 | −0.38330520 | −0.38322152 | $2.82\times10^{-9}$ |
| 48 | 0.14428220 | 0.14429719 | −0.38061362 | −0.38051180 | $5.34\times10^{-9}$ |

The potential overlap with the original slow mode exceeds 0.999998 on both grids. Removing net orbit work changes growth by nearly the same amount even though the original orbit work has opposite signs on the two grids. [Rates, overlaps and orbit work](results/3559-skew-orbit.csv)

On the circular density launch ($q=1.3$, $\epsilon=0.05$, $k_r\rho_{\rm thi}=0.025$), the matched stationary value is **0.07041913**. The independent $192\times640\times48$ undamped trace averages **0.070412** over 80–200. The tested grids have 48 poloidal cells, 24 magnetic-moment nodes and unit parallel damping. Each entry below is the trapezoidal time average of the real, launch-normalized potential.

| Parallel velocities | Orbit constraint | Window | Original | Skew |
|---:|---|---|---:|---:|
| 160 | Off | 80–100 | 0.06041852 | 0.06041858 |
| 160 | On | 80–100 | 0.06983705 | 0.06983674 |
| 160 | On | 80–200 | 0.06946221 | 0.06946236 |
| 320 | On | 80–200 | 0.07045454932 | 0.07045454882 |

At 320 velocities the broad mean changes by $-4.9\times10^{-10}$ and differs from the stationary value by $3.54\times10^{-5}$. The normalized moment stays within $2.4\times10^{-15}$ of launch through time 200 on both constrained skew runs. With the constraint disabled it drifts by 14.8% through time 100 at 160 velocities. These measurements distinguish the work identity from the separate stationary-moment requirement. [Scores and waveform RMS](results/zonal-skew-orbit.csv) · [Complex potential traces and refined reference](results/zonal-skew-traces.csv) · [Stationary reference](analytical-crosscode.md#stationary-reference-on-the-benchmark-geometry)

## Reproduction

From the repository root in an FP64 JAX environment, the following commands replay the constrained zonal case and the 3559 comparison. For the 160-velocity unconstrained zonal control use `--orbit-control observe --end 100` and omit `--nvpar 320`. Dropping `--skew-orbit` selects the matching original operator.

```bash
export PYTHONPATH=. JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
d=investigations/issue-201/scripts
out=$(mktemp -d)
python "$d/zonal_reference.py" corrected long "$out" --fine \
    --orbit-control curvature --skew-orbit --nvpar 320 --end 200

lab=/system/user/publicwork/volkmann
for n in 32 48; do
    python "$d/benchmark_3559.py" "$lab/issue201.I85RLq/issue201/out_3559/config.yaml" \
        "$lab/issue201-refinement.GUo30C/grid$n" "$lab/issue201-packet-scan.qK5taU/base$n" \
        "$lab/issue201-slow-conservation.xX6JNqbV/mode-$n.npz" --skew-orbit --dt .002 --steps 40000
done
```

The archived 3559 seeds are normalized original slow modes. The original columns use the RHS at launch and the skew columns use the mode after 80 further time units under the candidate. The zonal traces and summary measurements are stored in Git. The exported 3559 grids, CGYRO decks and kinetic checkpoints for the full rerun are on the lab work drive. [3559 inputs and audit](/system/user/publicwork/volkmann/issue201-slow-conservation.xX6JNqbV) · [Zonal runs](/system/user/publicwork/volkmann/issue201-zonal-skew-20261202)

### Open-chain replay

The archived interior-only experiment predates the open-flux correction. The [19 final measurements](results/open-orbit-restarts.csv) give the last sampled complex rate and relative kinetic RHS residual of each run, in its driver’s time units. The 3559 rates use GKW normalization. Multiply the strong-drive ballooning rates by $\sqrt{2}$ to express them in $c_s/R$. The archived launcher selects the original fast checkpoint and exported geometry for each case. From the [lab run directory](/system/user/publicwork/volkmann/issue201-open-skew.X9g1bKSl), run `./run.sh 3559 GPU`, `./run.sh waltz GPU`, or `./run.sh kbm GPU` with an available GPU index. [3559 driver](scripts/centered_square_3559.py) · [Waltz driver](scripts/waltz_orbit.py) · [Ballooning driver](scripts/strong_drive_kbm.py)

## Deriving a single dissipation form from free energy and orbit invariants

A filter on one named eigenmode cannot specify an operator on general initial data. Start with three inputs that can be specified before a run. Use the actual field-eliminated free energy, a kinetic curvature penalty with its quadrature and boundary form, and the space of stationary solutions supplied by collisionless orbit dynamics. The derivation below is for linear, time-independent coefficients and positive energy on the gauge-fixed state space. Keep physical drive, collisions, and any prescribed boundary influx in their own balances.

Write the evolved state as $g$, the physical distribution as $f=Fg$, and the energy as $g^*Gg/2$. Let $B$ include the square root of the curvature-loss quadrature, so the raw penalty is $\|Bf\|^2$. The choice of $B$ specifies the artificial resolution scale. Let the independent columns of $Z$ be physical stationary states in evolved coordinates whose conserved moments are $Z^*Gg$. On the circular orbit grid these are all zero transit and bounce harmonics of the energy conjugate, pulled back to the evolved state. On the Cartesian circular grid the current construction supplies one such column per active radial harmonic. Compute these columns from the orbit equations independently of the launch, measured residual or wave frequency. [Orbit-average theory](https://arxiv.org/abs/1505.03000) · [Discrete orbital reference](analytical-crosscode.md#stationary-reference-on-the-benchmark-geometry)

Write $H=BF$. Requiring that every protected equilibrium have zero artificial loss, and retaining as much of the original loss as possible on every other state, determines the quadratic form
$$
q_c(g)=\min_a\|H(g-Za)\|^2
       =\|(I-\Pi)Hg\|^2,\qquad \Pi=\operatorname{proj}_{\operatorname{ran}(HZ)} .
$$
Indeed, any positive Hermitian form $q$ dominated by $\|Hg\|^2$ and vanishing on $Z$ satisfies $q(g)=q(g-Za)\leq\|H(g-Za)\|^2$ for every $a$. Taking the minimum proves maximality. This also covers zero or linearly dependent stationary curvatures. Choose the artificial term to be self-adjoint in free energy, which excludes an artificial reversible term invisible to this loss. The unique corresponding update is
$$
D_c=-G^{-1}H^*(I-\Pi)H.
$$
It satisfies $D_c Z=0$, $Z^*G D_c=0$ and $\dot W_D=-q_c(g)$. If the collisionless transport discretization $A_0$ already has both null identities, keep it. If it leaks the specified invariant, retaining its weak form between states with zero stationary overlap gives $A_{0,c}=C A_0 C$, with $C=I-Z(Z^*GZ)^{-1}Z^*G$. The closed, undriven generator is $A_{0,c}+D_c$. Physical transport needs its own energy balance on the complement. The earlier trial instead used $C D C$ on damping as well. Its energy-orthogonal subtraction chooses a generally different $a$ from the curvature minimizer. The new form keeps at least as much loss on every state as any form satisfying the stated domination and null constraints.

**Charge and current in the two-field solver.** With kinetic quadrature $M$, $Kg_{\rm phys}=g_{\rm phys}+u\phi(g_{\rm phys})$ for a physical distribution, and $G=MKF=F^*MK$ in the mixed coordinates. Thus $G^{-1}F^*=K^{-1}M^{-1}$. The final operation on the raw kinetic source $d=-M^{-1}B^*(I-\Pi)Bf$ is always $\dot g_D=K^{-1}d$. In a local polarization row $L\dot\phi_D=\rho\dot g_D$ gives $\dot\phi_D=\rho d/(L+\rho u)$. Both the neutral-to-charge and pre-existing charge terms therefore receive the same factor. Even when the curvature projection is nonlocal, it has norm at most one and there is no further projection after the field inverse in the damping term. The circular zonal solve uses its full poloidally coupled susceptibility. [Mixed-coordinate energy](../../docs/issue-201.md#incoming-characteristics-after-the-two-field-solve)

**Three independent checks.**

- On the single nonzonal 3559 block there are no toroidal zonal columns. For the single square with internal triples the measured damping work on the original fast checkpoint is $-0.34666508$ and on the free-end witness is $-6.90788$, in units of $2W$. The original native checkpoint work was $+2.29417$. The published restart that selects the growing slow branch used native end rows. Changing those rows to the whole-chain square moves the slow growth on 96 cells over $\Delta\theta=6\pi$ from $+0.07560$ to $-0.03229$. The joint derivation leaves the physical end flux to be specified. [End-work and branch measurements](e1-weak-polarization.md#boundary-work-of-the-coupled-charge-update)
- On a uniform periodic slab the protected constant parallel harmonic has no curvature, and the parallel Fourier blocks decouple. The construction recovers the charge-weighted square for finite-wave-number harmonics. At the fourth harmonic with 64 points per wavelength the recomputed discrete pole has damping magnitude 0.0012210 against 0.0011959 from collisionless theory. Its limiting artificial damping floor at zero polarization vanishes. [Pole equations](scripts/e1_slab_pole.py)
- On a circular orbit grid $F=I$ in the unitary coordinates, $G=I+RQ^{-1}R^*$, and $Z=G^{-1}U_0$ for the matrix $U_0$ of *all* orbit zero harmonics. Since $BU_0=0$, $BZ=-BR(Q+R^*R)^{-1}R^*U_0$. The potentially large set of protected equilibria costs at most the field rank in curvature space. With 4 energy nodes, 4 pitch nodes per interval and 8 orbit nodes, 48 equilibria remove three of 336 curvature directions. Evolving the original density launch to time 40000 gives 0.0689054972, within $5\times10^{-12}$ of its own grid's stationary field. With 6, 6 and 12 nodes and three poloidal harmonics the grid has 108 equilibria and approaches 0.07030838. The independent continuum calculation gives 0.07041913. Both discrete stationary levels were used only to score the evolved field. Reproduce with `JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python investigations/issue-201/scripts/constrained_curvature.py` and add `--energies 6 --pitches 6 --nodes 12 --modes 3` for the second grid. [Dense verification](scripts/constrained_curvature.py)

**Cartesian zonal test.** On the 48 × 160 × 24 evolution grid, use the same one independently calculated stationary orbit column as in the previous trial. Compress the undamped generator on both sides, then apply the curvature minimization to the separate unit-strength damping term. The normalized moment stays within $3.1\times10^{-15}$ of launch through time 200. The 80–100 mean is 0.069837 and the 40–100 waveform RMS is 0.001598, compared with 0.060419 and 0.008476 under charge weighting alone. On the broader 80–200 window the new mean is 0.069462 with 160 velocities and 0.070455 with 320, against 0.070412 in the refined undamped reference. For the isolated flow launch, the RMS is $3.90\times10^{-6}$ compared with $3.74\times10^{-6}$ for the previous two-sided trial. At ten times the radial wavenumber the new RMS is 0.030004, close to the previous 0.03000. These comparisons support the invariant and expose remaining transient and resolution errors. Run the existing zonal reproduction commands with `--orbit-control curvature`, adding `--end 200`, `--nvpar 320`, or `--flow-launch` for the stated variants. [Evolution driver](scripts/zonal_reference.py) · [New traces and 3559 work replay](/system/user/publicwork/volkmann/issue201-constrained-curvature.iD5MwKNb) · [Previous controls and references](analytical-crosscode.md#conservation-of-the-orbit-moment-that-carries-the-zonal-field)

The derivation determines the artificial dissipation once the stationary subspace, curvature and boundary form are specified. For prescribed homogeneous incoming data the [open-face derivation](open-orbit-flux.md) specifies the nonzonal orbit closure. A returning exterior and the stationary subspace for general shaped electromagnetic geometry remain open problems.
