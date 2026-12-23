# A GPU execution plan for SBP

**Design proposal.** The target is native CUDA throughput at equal grid, precision,
physics outside the parallel closure, and RK4 settings on H100, H200 and B300.
The first target is electrostatic, collisionless, with curvature damping,
`idisp=2` and the frozen Fourier origin. These are the two nonlinear performance
cases with the parallel closure changed. The proposal preserves the existing
norm, linked rows, physical face split, velocity grid and RK4 tableau.

The unit of work is an RK stage **including the inputs of the next field solve**.
For each species and magnetic moment, stream through parallel velocity once.
Update the distribution and accumulate two complex sums of the newly written
values. Those sums supply the next field solve, the adjoint correction and the
field part of damping. They cost 2/32 of a distribution on both target grids.
The separate open-face calculation needs velocity information that those sums
cannot contain. Keep that calculation on the faces.

## Operation map

Let $p=(s,k_x,k_y)$, $a$ be species, $v$ parallel velocity, and $m$ the magnetic
moment index. Use $P=n_s n_x n_y$, $G=n_a n_v$, $S=16 G n_m P$ bytes for a
complex128 state, and $F_o$ for the number of oriented open ends.

| Operation | Coupling and reuse | GPU owner and persistent output |
|---|---|---|
| Initial or externally modified state | Reduce over $v$ at fixed $(a,m,p)$ | Bootstrap the two sums once |
| Quasineutrality, adjoint, projected curvature | Reduce over $(a,m)$, with a radius-two $s$ stencil on one sum | Small kernel over $p$, outputs field channels |
| Adiabatic zonal solve | Reduce over the whole $s$ line only at $k_y=0$ | One line owner, including the transposed surface solve |
| Open-face characteristic penalty | Three samples per trace, then a projection over $m$ and a matrix action over species and $v$ | Face blocks, output reduced correction only |
| Nonlinear bracket | Whole perpendicular Fourier plane at fixed $(a,v,m,s)$ | Existing FFT path, consume its output in the RK update |
| Streaming, scalar face penalty, raw curvature | Shared $s$ line, four samples from each linked neighbour | Main block, no external stencil result |
| Trapping, weighted adjoint, velocity dissipation | Radius two in $v$, same $(a,m,p)$ | Five values in registers per thread |
| Drift, drive, hyperdiffusion, field lifts, RK4 | Pointwise after fields and face corrections arrive | Same thread, write accumulator, next state when needed, and next sums |
| Step boundary | RK4 rate and energy balance, diagnostics and possible normalization | Retain small fields, refresh any changed sums |

The stage graph is

```text
bootstrap once or receive sums from preceding stage
                       |
        compact field and correction solve
             |             |             |
       open faces     FFT bracket     local fields
             |             |             |
             +-------- ready ------------+
                           |
   g, base, accumulator -> stencil + RK -> new state, accumulator
                           |
                   next two sums  ----> next field solve
```

The face pass reads the ends of $g$. The FFT also reads $g$. They have no
dependency on one another once their fields are available. Concurrent launches
are optional because they compete for bandwidth. Cross-block reductions finish
at kernel boundaries. No grid-wide spin barrier is required.

## Why two sums suffice

This derivation uses the linear field response in `operators/sbp_parallel.py`.
All identities below apply on active modes. The constrained origin has separate
equations. A star is the Euclidean adjoint.

### Eliminate the inverse and its full-state transpose

Let $W=NM$, $A=\sqrt{M\alpha}$ with $\alpha$ the positive streaming scale,
$J$ map even fields $e$ to the gyroaveraged potential, $F$ denote the signed
Maxwellian multiplier and $X=FJ$. The stage already supplies $f,e$ and
$h=f+Xe$. Define $R$ by the stored local Woodbury rows and $U$ by the
surface lift. Thus $P_e=UR$, $K^{-1}=I-XP_e$ and $P_e h=e$. Here
$U=I+\ell b^*$ on adiabatic zonal lines, with lift $\ell$ and average $b$.
Elsewhere $U=I$. Preserve the actual small-diagonal branch at setup.

Write $L=\mathrm{diag}(u_{trap})D_v$, $G_f=\mathrm{diag}(\text{field\_gradient})$
and $Z=G_fJ-LX$. Then the remainder and its skew part are

$$
 B=L+ZP_e,\qquad
 \tfrac12(B-W^{-1}B^*W)h
 =\tfrac12\left[(L-W^{-1}L^*W)h+Ze-W^{-1}R^*U^*z\right],
 \qquad z=Z^*Wh.
$$

The first term needs only the zero-exterior five-point velocity stencil.
For indices $i,j$ its skew coefficient is
$(L_{ij}-W_j L_{ji}/W_i)/2$. Generate it from the actual quadrature,
including the end rows. The last term needs a field-sized reduction. For
the transpose use $U^*=I+b\ell^*$, which exchanges lift and average.
Reusing the forward surface formula here would change the energy balance.

For electrostatics $f=g$ and $J$ is independent of $v$. Accumulate at fixed
$(a,m,p)$

$$
 q=\sum_v w_v g_v,\qquad
 t=\sum_v W_v [G_{f,v}-(L F)_v]g_v .
$$

Here $LF$ means applying $L$ to the vector of signed Maxwellian samples.
The forward charge uses $q$ multiplied by the local charge, magnetic field,
$w_m$ and $J$. The adjoint uses
$z=\sum_{a,m}J^*t+(Z^*WX)e$. The small second coefficient can be computed
once. It vanishes by parity on symmetric electrostatic grids. Retaining it
avoids relying on parity for this step. Compute the $t$ weight from separable
velocity factors and geometry. In particular $G_f=-u_\parallel D_sF$ uses
the actual linked or open rows before multiplying by the local $J$.

### Move damping through the velocity sum

Let $\Delta$ be the undivided chain curvature, with its missing rows zeroed,
and $c=\mathrm{sbp\_disp}\, M |U|_{diss}/12$. The raw rate and final rate are

$$
 d=-W^{-1}\Delta^* c\Delta f,\qquad d_{final}=d-XURd .
$$

The Maxwellian is proportional to $\exp(-v^2)\exp(-2B\mu)$.
At fixed species and magnetic moment, factor
$W_v=b_v W_0$, $c_v=b_v d_v c_0$, $R_v=w_v R_0$ with
$b_v=w_v\exp(v^2)$. Subscript zero denotes a factor independent of $v$.
Use $d_v=1$ for RMS speed and $d_v=|v|$ for `idisp=1`. Then

$$
 Rd=\sum_{a,m}R_0
 \left[-W_0^{-1}\Delta^* c_0\Delta
     \left(\sum_v w_v d_v f_v\right)\right].
$$

For the default case the inner sum is exactly $q$. Apply the spatial
operator to $q$ **before** summing over $m$ or multiplying by the receiving
cell's $J$. Moving $J$, $c_0$ or the metric through the stencil would be
incorrect in varying geometry. At an open end $\Delta^*$ still contributes to
the endpoint from a neighbouring valid row. Generate each output gather from
the valid rows of $\Delta^* c_0\Delta$ at setup. Never mask the output merely
because the central row was absent.

For the other speed law add the weighted sum as a third channel. Factor the
velocity quadrature masks exactly, including any thresholded field weights.
If the rows do not share the same velocity factor, use independent sums for
the distinct rows. Validate the factorization at setup. The derivation does
not extend automatically to nonseparable equilibria or a changed velocity grid.

### Electromagnetic extension

Add the Ampère current sum on $g$. For $f=g+S_A A_\parallel$, correct every
required moment by its precontracted response to $S_A$. In particular use
$z=Z^*Wg+(Z^*WS_A)A_\parallel+(Z^*WX)e$. Include the pressure row and
the two even field components when enabled. Apply the skin response once.
The bracket advects $g$ with $\chi$, the magnetic drift acts on $h$, raw
curvature acts on $f$, and gradient drive alone carries `drive_scale`.
Keep these distinctions in the kernel interface.

## Where the work runs

### Compact solve

Start with one block per short $s$ line and tile of adjacent Fourier modes.
Loop over $(a,m)$, staging one $q$ line at a time for the curvature gather.
Accumulate charge, $z$ and $Rd$ in registers. Finish the zonal corrections
on the small arrays. Return $e$, $U^*z$ and $URd$. In electrostatics the
last two lifts can be combined where their velocity profiles are proportional.
Keep the rows factored as $w_v R_0$. Build compact coefficients directly
during setup so a full-size `field_rows`, `phi_weight`, or `field_gradient`
allocation is unnecessary on this backend, including during initialization.

### Open faces

For $x=Ah$ take the inward three-sample trace $u=(15x_0-10x_1+3x_2)/8$.
Use the endpoint factors evaluated at the physical face. For normal $n$,
the penalty before lifting is
$\max(nV,0)u+Q C_{face}Q^*u$. Compute the diagonal part from the local tile.
For the coupled part, use a block per face or a small group of adjacent
faces. Reduce over $m$ into shared memory, apply the real core to real and
imaginary parts together, and output only $C_{face}Q^*u$. The main stencil
applies $Q$ and the three lift weights. No scatter atomics are needed. For
one electrostatic basis vector per species the core has width 32 or 64.
Group open faces in Fourier storage order for adjacent loads. Larger ranks
can split the projection and matrix action into separate launches.

There is an exact storage opportunity on reflection-symmetric electrostatic
grids. The characteristic positive part is one half the absolute form plus
$nV/2$. Subtracting the scalar positive part cancels the signed term.
Velocity reversal preserves the metric and flips $V$, so the correction
commutes with reversal. Pair $v$ with $-v$ and form even and odd blocks in
the shared magnetic-moment basis. This halves dense storage and work.
Build the blocks in parity coordinates and verify the split against the
full face form, especially near small polarization. Do not silently drop a
measurable off-block component. Symmetric triangular storage is an additional
option if the unpack and synchronization costs are acceptable.

### Main stencil and update

Keep the state layout `[species,v,mu,s,kx,ky]` to share the perpendicular
FFT layout. A block owns one species, one $m$, one $k_x$, all $s$ and
eight adjacent $k_y$ values. Threads vary in $k_y$ first. This gives
128 or 144 threads for the target grids. Each eight-lane group reads 128
contiguous bytes of complex128 data. For small $n_y$ flatten adjacent
Fourier points and use the explicit link map. For long $s$ lines tile in
$s$ with appropriate overlap and keep the physical closures at block ends.

Each thread streams the complete $v$ line, unrolling a fixed register ring
of five complex values. Use explicit register rotation so dynamic indexing
cannot turn it into thread-local memory. Share only the current plane and
the linked halo. Stage the current and next plane in alternating slots with
a block barrier before consumption and safe reuse. A double buffer of raw
values with both halos uses $2(n_s+8)\,8\,16$ bytes, 6 or 6.5 KiB.
This excludes coefficients and extra staging. Keep the four neighbour taps
in $v$ private. Issue loads for future velocities and the RK operands early.
Limit live temporaries by consuming the derivative, damping and field terms
in sequence. Recompute simple products in preference to loading full tables.

- Interior rows use the centred radius-two derivative. Four closure rows
  on either end use the existing $4\times 6$ open or $4\times 10$ linked
  rule with correct right reflection and sign. At $n_s=8$ every row is a
  closure row. Self-links use the opposite end already in shared memory.
- For a remote link stage its four source cells once, including source-side
  geometry and fields. Share them among all four output rows and curvature.
  A neighbouring $k_x$ depends on $k_y$, so these loads may be scattered.
  Specialize fully open tiles to omit the gather. Keep mixed tiles and
  arbitrary loaded topologies correct via `ixminus` and `ixplus`.
- Factor $A_v(s)$ and $F_v(s)$ into velocity and spatial parts. The
  contribution of $D_s(AXe)$ can be formed once per line point outside
  the velocity loop because $J$ has no $v$ dependence. The main loop can
  then combine the streaming and raw curvature gathers of $g$ over the
  same taps. Keep distinct coefficient factors instead of materializing
  per-mode, per-velocity stencils.
- Accumulate the RK result and next sums from the value actually stored
  after rounding. Keep the same FP64 RK association. The input state must
  remain immutable while other blocks read linked neighbours.

Use the same ownership on Hopper and Blackwell. Start with coalesced loads
and a register pipeline. A bulk asynchronous copy is a candidate for
regular tiles if it replaces instructions and barriers. It cannot gather
arbitrary links. Treat FP64 throughput, register spills, shared-memory bank
conflicts and partial warps as separate risks. Avoid an automatic precision
change on B300. A different arithmetic path needs independent energy and
phase accuracy checks. See NVIDIA's [memory access guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory).

## Memory contract and limits

Counts below are array sizes or logical payloads from the actual analytic
topologies. They exclude transaction amplification, cache effects and
overlapping lifetimes. The centred radial grid generated from the kinetic
configuration's 192 request contains 191 points.

| Quantity | Adiabatic | Kinetic |
|---|---:|---:|
| $(n_a,n_v,n_m,n_s,n_x,n_y)$ | 1,32,8,16,85,32 | 2,32,12,18,191,32 |
| Open ends $F_o$ | 3,910 | 10,512 |
| Oriented links to a different $k_x$, $L_o$ | 1,360 | 1,330 |
| Entirely open $k_y$ columns out of 32 | 15 | 24 |
| State $S$ in MiB | 170 | 1,289.25 |
| Two sums in MiB | 10.63 | 80.58 |
| One scalar complex field in MiB | 0.66 | 1.68 |
| One reduced face vector, rank one, in MiB | 1.91 | 10.27 |
| Dense real face cores, rank one, in MiB | 30.55 | 328.50 |
| Two parity blocks per core in MiB | 15.27 | 164.25 |

For the default **steady-state** path budget the following per stage in
units of $S$. This isolates the large loads added to the RK update. It is
a design estimate. Actual HBM traffic and runtime remain unknown.

| Payload | Formula | Adiabatic | Kinetic |
|---|---|---:|---:|
| Next sums, write then read | $4/n_v$ | 0.125 | 0.125 |
| Four remote source cells per oriented link | $4L_o/P$ | 0.125 | 0.048 |
| Three state samples per open end | $3F_o/P$ | 0.270 | 0.287 |
| Read parity cores once, rank one | $4 F_o G^2/S$ | 0.090 | 0.127 |
| Reduced face output written and read once | $32 F_o G/S$ | 0.022 | 0.016 |
| **Selected overhead** | | **0.632** | **0.603** |

The useful comparison is one separate field reduction reading $S$ of
distribution data each stage, even before its weights. The design trades
that read for the listed work. There is only about $0.37S$ to $0.40S$ of
headroom against that single read. It can disappear through repeated
coefficient loads, uncoalesced links, extra face-vector fetches by different
$m$ blocks or spills. Order nearby $m$ blocks together for reuse. The table
counts one unique vector read across them, an optimistic cache assumption.
Without parity the respective subtotals increase by $0.090S$ and $0.127S$.
The table excludes field and geometry traffic, compact-stencil halos,
FFT workspace and bracket output, and any extra collision kernels.

The common RK state traffic has a separate minimum for this schedule.
Stage 1 reads the base once and writes accumulator and stage ($3S$).
Stages 2 and 3 each read base, accumulator and stage and write two arrays
($5S$ each). Stage 4 reads stage and accumulator and writes the answer
($3S$). Total $16S$ per RK4 step, before the overhead above. Specialize
the first and last stages so duplicate base loads and unused stores disappear.
For capacity budget a base, two alternating stage buffers and an accumulator
if aliasing the accumulator is legal. Allow a fifth buffer otherwise. Verify
XLA aliasing and count FFT allocations outside its pool. No additional
state-sized $h,x,d$, adjoint or linear RHS buffers belong in this design.

Use stage 4's final state for the next sums and the end-of-step field
diagnostic. Feed those into stage 1 of the next step inside the compiled
loop. Bootstrap after arbitrary input changes. Refresh affected moments
after projection, filtering or normalization. Keep the four stage fields for the adaptive timestep. Reduce the stage differences before releasing their buffers and evaluate the drift bound from the end fields.
A standalone linear RHS call needs its own input reduction and writes a
full rate. Its traffic cannot use the steady-state RK budget.

## Extensions that change the schedule

- **Model collisions.** The nine-point stencil reuses the velocity ring
  and needs adjacent $m$ rows. For each conservation weight $w$, use
  $w^* C f=(C^*w)^*f$. Precompute the row using the actual boundary
  stencil and self-collision subset when selected. Carry the extra sums
  per species to avoid storing and reducing a separate collision RHS.
- **Characteristic volume damping.** Preserve both central-cell terms
  of $L_3^*\bar B L_3$. The diagonal part is a radius-three stencil.
  Project each third difference onto the bases of its two central cells,
  apply each core to its two incident differences, and lift the results
  with the correct transpose. The current rank-one dense volume cores alone
  take 340 and 3,438 MiB on these grids. Treat their representation as a
  separate design problem. The curvature budget does not cover this option.
- **Origin and full Landau.** Skip the inactive Fourier origin in the main
  path. A frozen origin has zero rate. For a constrained origin use its
  cut-box orbit, field constraint and optional collision solve on a compact
  $G n_m\times n_s$ slice. Write just those RK entries and project at the
  same step boundary as the reference. The current dense Landau matrices
  cost $8n_s(G n_m)^2$ bytes. Investigate sharing identical geometry and
  parity blocks when valid, then a matrix-free representation if necessary.
  No dense Landau data is required for the proposed bulk kernels.
- **Multiple GPUs.** Prefer species or $m$ partitioning first. Finish
  partial field, adjoint and curvature contractions locally and reduce
  only the small channels. Sum face projections across $m$ shards and
  account for species coupling in the reduced core. Splitting $v$ also
  needs a two-plane halo and local partial sums. Keep Fourier planes local
  for the bracket. Collision corner halos require separate handling.

## Implementation order and correctness gates

1. Build the compact coefficient representation alongside the independent
   JAX reference. Verify $P_e h=e$, adjoint reciprocity and the contracted
   damping identity with random complex data on both link orientations,
   mixed open ends, self-links, zonal lines and the eight-cell minimum.
2. Implement the face projection and the compact solve, then the combined
   stencil and RK kernel. Wire them through the backend operations and RK
   loop so the sums remain internal to a solve. Use the same kernels for
   standalone rates with a bootstrap. Preserve JAX for differentiation.
3. Check per-term rates, face work, curvature work, the collisionless energy
   identity, the slab wave and recurrence, all four RK states and long-run
   observables. Check initialization, restart, normalization and final fields.
   Compare the parity form against the unsplit penalty before enabling it.
4. Only then judge native parity on the same nonlinear workload, with the
   same bracket, precision and timestep policy. Check the compiled buffer
   lifetimes and register spills as well as time per simulated interval.
   A faster stage that forces smaller timesteps would miss the objective.

The CPU algebra check for this proposal evaluated the rewritten parallel
rate on 12 small configurations and two additional 32-velocity cases with
a reduced Fourier box. Relative differences were below $1.2\times10^{-16}$
in those cases. It reused the original derivative and face lift. It did
not exercise a CUDA schedule, replace the characteristic split, or establish
a speedup. The largest observed relative reversal defect of an electrostatic
face core was $1.21\times10^{-12}$ or less. That is a reason to check the
parity construction independently before using it.
