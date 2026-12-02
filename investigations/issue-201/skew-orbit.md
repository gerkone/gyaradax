# Candidate orbit correction for the linear cyclic benchmarks

The candidate combines the charge-weighted curvature square with a weighted skew-adjoint orbit operator. In the collisionless circular zonal problem it also protects the field-carrying orbit moment. In the three-turn 3559 problem the skew change moves slow-branch growth by about $+1.5\times10^{-5}$. In the zonal problem it preserves the accuracy previously obtained with the orbit constraint. Both benchmarks expose the candidate through `--skew-orbit`. Its validation so far covers these two linear initial-value problems.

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
The remaining orbit term satisfies $\operatorname{Re}\,h^*M(T-S_M)h=0$ for every $h$. This removes *all* net orbit work, including any component representing physical flux through the finite velocity cutoff. An open parallel chain also has end work and requires its own boundary balance. [Weighted adjoint](../../gyaradax/operators/orbit.py) · [Original 3559 work and velocity-face estimates](results/3559-pre-skew-work.csv)

## Circular zonal constraint

Write $Kf=h$, $G=MK$, and $s=K^{-1}b$, where $b$ is the independently computed drift-phase-weighted orbit average for a uniform potential. Let $C=I-s(s^*Gs)^{-1}s^*G$ on each active radial harmonic. For the loss-weighted curvature $B$, write $\Pi_{Bs}$ for the orthogonal projection onto the span of $Bs$. The actual zonal update is
$$
\dot f=C(A_{\rm phys}-S_M K)Cf
       -G^{-1}B^*(I-\Pi_{Bs})Bf.
$$
Here $A_{\rm phys}$ is the undamped generator including magnetic drift. The two-sided projection preserves the stationary state and its dual moment. The separate curvature term also annihilates $s$ and dissipates exactly $\|(I-\Pi_{Bs})Bf\|^2$ in free energy. In 3559 the linear block has a single nonzonal harmonic and the charge-weighted square acts without this zonal projection. [Curvature derivation](README.md#deriving-a-single-dissipation-form-from-free-energy-and-orbit-invariants) · [Circular orbit integral](scripts/zonal_orbit_moment.py)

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
