# Charge continuity and electric work at the perpendicular origin

In a varying magnetic field the present SBP orbit sends a locally charge-neutral, current-free distribution out of the charge-neutral subspace. This occurs with collisions and all numerical damping removed. The off-diagonal spatial entries of the defect follow directly from the amplitude used inside the parallel derivative. The mirror operator acts within each parallel cell and cannot cancel those entries. This identifies a defect in the operator that removing the final mask would expose. The production mask currently freezes the entire origin block.

## Measurements

The audit applies the production JAX linear stage to every coordinate vector in complex128. There are 40 dense cases. The kinetic electrostatic cases use two species, both SBP closures, uniform and circular orbits, and parallel grid sizes 8, 9, 16, and 32. The s-alpha and shaped Miller cases use both closures and all six supported combinations of electron and field models at 8 parallel cells. All dense cases use 8 parallel-velocity cells and 4 magnetic-moment cells. The uniform control uses exactly constant magnetic field and parallel metric and zero mirror speed on the same closed chain. Miller uses elongation 1.4 and triangularity 0.22. The species mass ratio is 0.04 and the velocity box extends to 3 thermal speeds. These tests cover the analytic builders and an exact uniform-orbit control. Sampled input files and full-box nonlinear trajectories are outside this measurement.

The public stage includes the field solve and mixed-variable conversion. A second call changes only the final activity flag in a copy of the precomputed data. The field rows and boundary topology are those built for the true origin in both calls. To measure the free orbit, the audit independently prescribes zero fields on the physical distribution. It verifies the sum of the isolated orbit, damping and collision matrices against this prescribed-field RHS. The collision-on minus collision-off difference is also checked against the collision kernel acting on the physical distribution from the mixed-variable conversion. [Stage entry point](../../gyaradax/backends/ops.py) · [Final mask](../../gyaradax/backends/_jax.py) · [Origin precomputation and orbit](../../gyaradax/operators/sbp_parallel.py)

**Collision witness.** For either closure in the circular two-species case at 8 parallel cells, take a unit perturbation at zero-based indices (species 1, parallel velocity 3, magnetic moment 0, parallel cell 3). The collision kernel gives a maximum slope of 0.18552. The unmasked stage difference gives 0.18552. The public stage difference and every entry of the public linear generator are exactly zero.

### Charge residuals by term

The entries below are normalized maximum matrix entries for the 8-cell two-species kinetic case. For the orbit the residual is \(R=Q L_o-G^\dagger J\). Streaming uses the same divergence target so its residual plus the mirror charge equals the combined orbit residual before normalization. Every other term uses \(Q L\). Write \(m(X)=\max_{ij}|X_{ij}|\). Each scale is \(m(|Q|\,|L|)\), raised to at least \(m(G^\dagger J)\) when subtracting a target. A zero operator gets residual zero. Each row has its own scale.

| Contribution | Uniform 4–1 | Uniform 4–2 | Circular 4–1 | Circular 4–2 |
|---|---:|---:|---:|---:|
| Streaming and mirror together | 3.8e−16 | 4.8e−16 | 0.0873 | 0.1602 |
| Streaming alone, minus target divergence | 3.8e−16 | 4.8e−16 | 0.261 | 0.261 |
| Mirror alone | 0 | 0 | 0.0873 | 0.0873 |
| Parallel curvature damping | 1.00 | 1.00 | 1.00 | 1.00 |
| Parallel-velocity fourth difference | 0 | 0 | 0.1875 | 0.1875 |
| Perpendicular hyperdissipation | 0 | 0 | 0 | 0 |
| Full test-particle collisions, closed flux | 1.1e−16 | 1.1e−16 | 1.6e−16 | 1.6e−16 |
| Same collisions, open velocity boundaries | 0.155 | 0.155 | 0.152 | 0.152 |

- **Parallel damping** generates local charge in every geometry tested. It preserves the surface-integrated charge to roundoff on the uniform control. For the two circular cases the normalized integrated residuals are 0.0644 and 0.0442. The normalization is \(m(\mathbf1^T W R)/(\max_i W_i\,\mathrm{scale})\). This term is the curvature damping of the SBP closure.
- **Velocity damping** gives charge only from the outer two parallel-velocity columns at each end, to roundoff. Summing a centered fourth difference with zero exterior samples leaves these boundary columns. The coefficient vanishes for the uniform orbit in this setup.
- **Collisions** preserve charge to roundoff with the velocity-face fluxes closed. The separate pitch, energy-diffusion, friction and full Xu-restoring variants all gave normalized residuals below \(4\times10^{-16}\). With the mass-conserving boundary option off, interior columns still cancel to roundoff and boundary columns contribute to the charge balance. This is a velocity-boundary flux for that prescription.
- **Orbit** defects extend into the interior. Dropping the outer two parallel-velocity columns at each end leaves residuals 0.0398 and 0.0687 in the circular cases. The example below also avoids both magnetic-moment boundaries.

### A compatible distribution that produces charge

Use the circular 4–1 case above. At parallel cell 2 and parallel-velocity index 4 of the ions, set the perturbation at magnetic-moment indices 1 and 2 to \(1\) and \(-0.6\). The other entries vanish. The two charge weights are in the ratio \(3:5\), and both nodes have the same parallel velocity. Thus charge and current vanish in every cell. Applying the measured matrices gives \(\max|Q f|<10^{-15}\) and \(\max|J f|<10^{-15}\). The undamped, collisionless charge derivative before masking is

\[
Q L_o f=(0.016412,\;-0.079445,\;0.076331,\;-0.047741,\;0.005968,\;0,\;0,\;0)^T.
\]

In particular the charge deposited at cell 1 originates at cell 2. A collision, mirror, or velocity-boundary row cannot move this charge between parallel cells. The data also satisfy the weaker kinetic electrostatic compatibility condition \(G^\dagger Jf=0\).

### The offending matrix entry

Let \(D\) be the actual closed-chain SBP derivative, \(N\) its diagonal norm, \(F_i\) the parallel geometry factor and \(B_i\) the equilibrium field. Then \(G=F D\), \(W_i=N_i/(B_i |F_i|)\), and \(G^\dagger=W^{-1}G^T W\). For a velocity node \(a\) (including species), write \(q_{ia}\) for its charge weight, \(u_{ia}=-F_i v_a\), and \(A_{ia}=\sqrt{M_{ia}\,\mathrm{scale}_i}\) for the SBP streaming amplitude. At the true origin \(q_{ia}/B_i\) is constant in \(s\). The streaming row is \(u_{ia} A_{ia}^{-1}\sum_j D_{ij} A_{ja} f_{ja}\). The SBP identity \(ND=-D^T N\) gives \((G^\dagger J)_{i,ja}=q_{ia}u_{ia}D_{ij}\) for fixed orientation. Consequently for \(i\ne j\),

\[
R_{i,ja}=(G^\dagger J)_{i,ja}\left(\frac{A_{ja}}{A_{ia}}-1\right).
\]

In the present normalization \(M\) is proportional to \(1/(|F|F_M)\) and the speed scale to \(|F|\). Thus \(A_{ja}/A_{ia}=\exp[\mu_a(B_j-B_i)]\) at fixed velocity. The ratio is one in the uniform control. A varying field makes it depend on magnetic moment, so even two opposite charge contributions at the same velocity can stream into another cell with unequal weights. The audit checks this formula against the combined orbit matrix at every off-diagonal spatial entry. The largest error relative to the maximum divergence entry is \(7.2\times10^{-16}\) or smaller across all 40 cases.

### Parallel nullspace and electric work

The SVD of the actual \(G\) gives one null vector at \(n_s=9\) and two at \(n_s=8,16,32\) for both schemes on the uniform and circular chains. The rank threshold is \(n_s\epsilon_{64}\sigma_{\max}(G)\). The even-grid result follows in part from the even rank of the real skew matrix \(ND\) and its constant null vector. Multiplication by nonsingular \(F\) preserves the kernel. The second vector alternates in sign with a modified amplitude near the SBP closure. At 8 cells its overlap with the normalized alternating vector is 0.970 for 4–1 and 0.884 for 4–2. The JSON includes the vectors and full singular spectra. With positive diagonal \(\Sigma\), the elliptic matrix \(G^\dagger\Sigma G\) inherits exactly this kernel. Removing only the constant leaves an undetermined direction on even grids.

The charge table gives \(Q\), the Ampère numerator divided by \(\beta\) gives \(J\), and minus half the mixed-variable conversion coefficient gives \(T\). For compressive fields the audit forms the physical charge moment separately from the pressure-coupled field numerator. The kinetic weight is \(P=NM\). Across the 40 matrices, normalized \(QT\) is at most \(2.5\times10^{-16}\), \(JT\) is diagonal with entries from 0.523 to 13.787, and \(PT-J^TW\) is below \(4.4\times10^{-16}\) relative to \(J^TW\). The parallel Ampère skin diagonal divided by \(\beta\) agrees with \(2JT\) to \(5.2\times10^{-16}\) where enabled.

The assembled column acting on a prescribed potential, \(E_\phi\), has a separate defect. On the circular 8-cell grid, \(m(E_\phi+TG)/m(TG)\) is 0.0201 for 4–1 and 0.0168 for 4–2. Even a spatially constant potential produces a slope, with \(m(E_\phi\mathbf1)/m(E_\phi)\) equal to 0.00767 and 0.00389. The origin inverse rows are zero, so the undamped orbit acts on \(h=f+b\phi\) through the same \(P\)-skew matrix \(L_o\), with \(Pb=Q^TW\). Substituting \(E_\phi=L_o b\), \(P L_o=-L_o^T P\), and \(PT=J^TW\) gives

\[
P(E_\phi+TG)=-R^T W .
\]

The weighted-transpose identity holds to \(6.5\times10^{-16}\) relative to \(m(PTG)\) across all 40 cases. The prescribed potential contributes zero instantaneous charge to roundoff, with \(m(QE_\phi)/m(|Q|\,|E_\phi|) < 2.3\times10^{-16}\). Changing a scalar field denominator alone therefore cannot remove the charge source on the compatible example. The local force and moment tables can be retained as a reciprocal pair on the cases tested. [SBP orbit and field lift](../../gyaradax/operators/sbp_parallel.py) · [Current and force tables](../../gyaradax/operators/ampere.py)

## Refinement

A smooth, spatially varying distribution with both velocity parities and fifth-order zeros at the outer velocity faces tests consistency. The charge-rate scale is the weighted RMS of the absolute input charge contributions summed over velocity. The figure uses joint refinement at fixed velocity-box extent. Each grid doubles all three dimensions.

![Weighted orbit continuity residual in circular geometry](orbit-refinement.png)

From \((n_s,n_v,n_\mu)=(8,8,4)\) to \((64,64,32)\), the normalized orbit residual decreases from \(1.13\times10^{-4}\) to \(1.38\times10^{-5}\) for 4–1 and from \(1.93\times10^{-4}\) to \(2.68\times10^{-6}\) for 4–2. Parallel damping drops from about 0.0095 to \(2.8\times10^{-5}\) for both. Velocity damping drops from about \(2.4\times10^{-6}\) to \(1.8\times10^{-12}\). Closed-flux collisions stay at roundoff. The smooth perturbation suppresses open-boundary charge flux as the grid resolves its vanishing tails. A fixed coarse velocity grid leaves the velocity-damping residual near \(2.4\times10^{-6}\) as \(n_s\) increases from 8 to 32. On those same grids the full orbit matrix retains an absolute residual above 34. Smooth convergence and exact finite-grid preservation are distinct requirements.

For a separate smooth potential the relative force error uses the full kinetic \(P\)-norm. It reaches about 0.002 for both schemes at the finest joint grid. The 4–1 value increases between the last two levels. The data support no uniform order claim for this force on the fixed velocity box. On the 64-cell joint grid the outer two parallel-velocity rows at each end carry 98.8% of the squared force error for 4–1 and 94.9% for 4–2. The JSON reports the interior contribution with the same full-force denominator.

## Reproduction and data

Run from the repository root with the project's JAX Python. Each JSONL row is one case. The measurements used the unsharded CPU backend, JAX and jaxlib 0.10.2, NumPy 2.4.3, and the working tree based on commit `1c91767`. The saved NPZ uses NumPy C-order flattening of the solver state, with matrix rows indexing outputs and columns indexing inputs.

```bash
export PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python investigations/sbp-origin/audit.py --suite matrix > matrix.jsonl
python investigations/sbp-origin/audit.py --suite models > models.jsonl
python investigations/sbp-origin/audit.py --suite refinement > refinement.jsonl
python investigations/sbp-origin/audit.py --suite single --matrices circular-8.npz
```

[Audit program](audit.py) · [Matrix results](matrix.jsonl) · [Field-model results](models.jsonl) · [Refinement results](refinement.jsonl) · [Representative matrices and compatible input](circular-8.npz)

The JSON field `interior` excludes two parallel-velocity nodes per end for the orbit and numerical damping, and one node per end in both velocity dimensions for collisions. The field `compatible` is the maximum entry after right projection onto the common kernel of \(Q\) and \(G^\dagger J\) in Euclidean coordinates, with the original term scale. The full public-stage measurements include all enabled fields. The continuity residuals refer to the free orbit and separately prescribed force. Establishing a constrained field solve or locating the first growing finite-wave-number mode requires other experiments.
