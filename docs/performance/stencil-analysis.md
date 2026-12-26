# CUDA stencil analysis

Use this workflow to identify which part of a composed linear RK4 step to investigate. Start with the actual grid, geometry and precomputed operators. The analysis reads native shift maps, SBP links, face slots, basis ranks and pole tables. Small C++20 host programs use the production scheduling headers. The CUDA kernels need no instrumentation.

## Run a study

From the repository root, use the solver environment with a C++20 compiler (`CXX`) and CUDA runtime headers (`CUDA_HOME` if outside the environment). Compiled host probes are cached under the local temporary directory. Offline analysis needs neither a GPU nor a built CUDA backend.

```bash
casefile=configs/kinetic/nonlinear/benchmark.yaml
JAX_PLATFORMS=cpu python -m gyaradax.performance "$casefile" \
    --scheme upwind --fields ab --collision-frequency 0.001 --device h200 \
    --output upwind.json --html upwind.html
```

The CLI selects single-device linear, fixed-step, fused FP64 execution. Choose a single-device YAML. The grid and electron model come from that file. Use `configs/adiabatic/nonlinear/itg_high_shear.yaml` for an adiabatic study. Omit optional overrides to retain the file's closure, fields and collisions.

| Option | Effect |
|---|---|
| `--scheme native` | Native parallel closure |
| `--scheme curvature` or `--scheme upwind` | Linked SBP 4-2 with the chosen damping |
| `--fields es`, `a`, `b`, `ab` | Electrostatic, A∥, B∥ or both. EM overrides select projection mode 2 and use β = 0.01 if the config supplies zero or no β. Solver restrictions still apply. |
| `--collision-frequency F` | A positive value overrides the frequency. Zero disables collisions. |
| `--device h100` or `h200` | Advertised SXM ceilings. The default is H200. |
| `--device FILE` | Device limits and measured rates from a calibration file |
| `--compare FILE` | Add a prior study to the HTML report. Keep device, shape, physics and scheme fixed. |

On an assigned GPU, with the CUDA backend built and `nvcc` available, calibrate once and reuse that JSON across revisions. Limit visibility to the target GPU.

```bash
python -m gyaradax.performance.calibrate --output device.json
python -m gyaradax.performance "$casefile" --device device.json \
    --scheme upwind --fields ab --collision-frequency 0.001 \
    --measure 10 --capture profiles --output baseline.json --html baseline.html
```

Calibration runs independent scalar double-precision FMA chains and a streaming copy larger than L2. It records CUDA event samples, hardware limits and median rates. The copy counts both reads and writes. Calibration leaves tensor, L2 and shared bandwidth ceilings unset. Supply independently measured `tensor_tflops`, `l2_gbs` or `shared_gbs` in the device JSON when available. A missing tensor ceiling makes the mixed-kernel estimate optimistic.

The [H100](https://www.nvidia.com/en-us/data-center/h100/) and [H200](https://www.nvidia.com/en-us/data-center/h200/) presets use 34 scalar and 67 tensor FP64 TFLOP/s with 3350 and 4800 GB/s respectively. The [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) gives the shared memory limits. Rates are decimal. Byte counts are integral.

## Match measurements to the model

`--measure N` compiles the solver step, runs three warmups and records N synchronized calls from the same initial state. The median includes host dispatch. `--capture DIR` repeats those N calls in a separate JAX profiling session under a fresh directory. It joins the resulting GPU events to the model automatically. Keep raw captures on a drive with enough free space.

For an existing capture, pass either `--trace FILE` (JAX Chrome JSON, optionally gzipped) or `--nsys FILE` (Nsight Systems SQLite). Select a warmed region with whole RK4 steps from one case and one GPU. Exclude initialization, warmups and unrelated runs. Four main sweeps define a step. A launch-count discrepancy suppresses the affected family's timing. When the trace shows a native output field solve after each fourth sweep, its time is listed separately. Scans may eliminate that solve. Available grid, block and dynamic shared-memory dimensions are checked against the corresponding plan. A compatible grid alone cannot establish that two runs have identical physics.

For adaptive SBP captures, each RK4 trial counts as one step, including rejected trials, which end after the third stage. The volume time includes `sbp_volume_measured` at stage 3 and `sbp_volume` at the others. Only the ordinary sweep supplies geometry and occupancy evidence for the fixed-step model. The model omits the fused measurement work.

Add `--ncu counters.csv` with or without a timing trace. For example, export a report with `ncu --import run.ncu-rep --page raw --csv --units base > counters.csv`. Use demangled kernel names. Useful metrics include DRAM bytes, L2 sectors, FP64 DADD, DMUL and DFMA thread instruction sums, active warps, and registers per thread. The importer keeps original values and units. Missing metrics remain unknown. NCU replay durations stay separate from activity and whole-step timings. Achieved occupancy from NCU and theoretical occupancy from JAX are different measurements. Collect all RK variants in their normal proportions for amplification ratios. The importer checks count multiples, which cannot detect repeated sampling of just one variant.

## Explore fusion and residency

Every study searches the linear update. For a build with compiler evidence, capture the CUDA build output from a build directory configured for the target architecture. The project already requests verbose ptxas output. An incremental build that skips the CUDA objects will have no entries for those objects.

```bash
cmake --build "$build" --parallel 8 > cuda-build.log 2>&1
JAX_PLATFORMS=cpu python -m gyaradax.performance "$casefile" \
    --device h200 --scheme upwind --fields ab --collision-frequency 0.001 \
    --ptxas cuda-build.log --min-blocks 2 --trace run.trace.json.gz \
    --output composition.json --html composition.html
```

The host probes require the toolkit's `cuda_occupancy.h` and runtime headers. The log reader uses `c++filt`. A trace, compiler log and residency filter are all optional. Use the same build for tracing and compiler evidence when possible.

Read the three estimates together. **Ideal stage fusion** assumes unlimited on-chip storage. **Lowest estimate passing the filters** searches the modeled cuts and mappings. **Current schedule** uses the production dispatch. All three cover the same modeled operations. The timing of the real solver step is reported separately. No candidate kernel is generated or installed.

### Search space and legality

A vertical bar in the report means a launch boundary. For example, `collision + volume | RK + moments` writes a complex slope per phase-space point and consumes it in a second kernel. That kernel retains the next distribution as an externally visible output while reducing it over velocity. There is no second read of that distribution for moments. Stage two also needs the mixed half-step for the SBP accumulator. The first and last stages have different aliasing and output requirements.

The search enumerates contiguous partitions of local collisions, the volume stencil, RK accumulation and outgoing moments where present. It keeps the same partition over four stages. In a split collision pass, each lane sweeps a velocity column with three private windows. For electromagnetic SBP this repeats physical reconstruction. The rate enters the volume **before** its mask and origin replacement. Native collision corrections that require global moments stay separate. Native candidates keep the selected field-line and mode tiling.

SBP evaluates compact and wide templates for each cut. The C++ probe uses the runtime schedules to compute shared memory, strip sizes and halo counts. With local collisions, eight partitions give 16 SBP update candidates. Native sweeps without outgoing moments have four candidates.

A separate SBP experiment assigns all species and velocities at one open face to one block. It requires a dense one-to-one slot map and a precomputed inverse mapping. The block publishes the entire trace in shared memory, synchronizes, then performs the chunked characteristic reduction. The search includes this change in the best estimate only if it passes the resource filters and reduces modeled time. The current trace and response kernels use different block mappings. The experiment changes access order and may lose coalescing. Projection to poles, poles to volume, and response to volume still cross block ownership. The report explains which dependencies prevent direct fusion. These experiments cover a finite set of mappings.

### Evidence and limits

- `--min-blocks N` requires at least N resident blocks per SM for each launch in an update candidate, and for the optional fused face block. The default is one. Unchanged launches outside the search retain their modeled costs.
- `--ptxas FILE` matches complete verbose records by SM and sweep template. `--exclude-spills` filters known spills in the matched sweep images. Missing records leave spill status unknown. A compiler spill count can include work outside the sweep loop. It is never multiplied by grid size to estimate runtime traffic.
- The current sweep uses observed registers and static memory when available, then compiler data, then the scheduler's register budget. Candidate split passes use 128 threads and estimate live data registers. These estimates omit compiler temporaries and addressing. Overlapping ranges add, disjoint ranges may reuse space. The face experiment takes the larger of live data and observed individual register counts when supplied.
- The toolkit occupancy calculator applies register and shared allocation rounding, partial warps, block limits and driver reservation. The report gives both the current register headroom and the threshold for one more block. Other limits can still prevent that block. Warp occupancy includes partially filled warps. Trace tools can instead report the fraction of active thread slots. Neither quantity measures achieved occupancy.
- The ranking uses the schedule roofline for each serial launch. It does not multiply peak throughput by occupancy. Use the requested bytes, shared transfers, barrier counts and uncached scenario to investigate ties. Peak rates alone cannot price latency hiding, spills or the cost of a barrier. A candidate passing the filters still needs compilation, a correctness check and a warmed measurement.

For programmatic use, pass `min_blocks`, `exclude_spills` and the result of `gyaradax.performance.resources.read_ptxas(path, device.sm)` as `compiler` to `from_solver`. The JSON `composition` section holds the per-stage buffer cuts, residency limits, rejected candidates and independent face experiment. Re-evaluate filters on a study by changing `composition["min_blocks"]` or `composition["exclude_spills"]` and calling `gyaradax.performance.composition.select(composition)`.

## Interpret the report

For a fixed operator and factorization, assume perfect overlap of compute and transfers. The time of a launch is the maximum of scalar FLOPs divided by scalar rate, tensor FLOPs divided by tensor rate, and bytes divided by each applicable bandwidth. Sum serial launch times over each of four stages. A real FMA counts as two operations. The report keeps four scenarios separate.

| Scenario | Assumptions |
|---|---|
| Ideal fusion | Within each stage, keep private intermediates on chip. Count useful arithmetic, each external input once and final outputs once. Assume nested slices for repeated names. |
| Per-kernel reuse | Charge each modeled operation its distinct logical inputs and outputs. Count useful arithmetic. |
| Schedule | Include modeled padding, repeated arithmetic and tensor fragments. Keep one HBM transfer per distinct input or output. Optional L2 and shared terms charge requested and logical shared traffic respectively. |
| No cache | Charge every counted global request to HBM, including selected table reloads and halo reads. |

These are conditional estimates. Ideal fusion can require infeasible storage or synchronization. Cache residency between launches can also reduce HBM traffic below the per-kernel estimate. Requested bytes omit transaction rounding and some scalar reloads. The model does not predict bank conflicts, instruction issue, register spills or launch latency. Each report lists further coverage limits, including omitted XLA work. The modeled times cover different scopes across closures. Use the measured whole step for end-to-end comparisons.

Start with the largest positive **gap** (activity minus per-kernel reuse) in milliseconds per step. This ranks investigation targets. It gives no guarantee of recoverable time. Ratios above one are left visible so that cache assumptions, mismatched captures and counting errors can be checked. The scalar roofline omits mixed tensor kernels. Their separate rate terms remain in the stage details. Compare observed DRAM traffic with unique bytes and scalar instruction counts with useful scalar work before changing tiling or fusion. Retest numerical parity and the warmed whole step afterwards.

## What is counted

- **Native** uses the actual shift and class maps. Open taps, same-line wraps, remote radial modes, padded lanes, velocity chunks and collision windows have separate counts. Field reductions and per-species conservative projections precede the fused update. JAX reductions are logical groups.
- **SBP** enumerates balanced strips, internal and linked halo loads, open zero-fill slots, correction rows, peer taps and active face slots per spatial plane. The trace projection, characteristic response and volume lift have distinct costs. Fully linked grids can skip the face kernels.
- **Upwind** counts complete third differences and the union of incident cells. It models the reduced projection, Woodbury systems, pole batches, parity transforms, correction buffers and synthesis. The solve follows scalar or tensor dispatch, including split directions and padded fragments. Offline dispatch assumes the compiled PTX target matches the device SM.
- **RK4** tracks different reads, writes and aliases at each stage. The manifest's shared allocation is bytes per block. A work record's shared traffic is the estimated total transferred across the launch.

For a prepared linear solver, reuse the same analysis from Python.

```python
from pathlib import Path
from gyaradax.performance.model import PEAKS
from gyaradax.performance.profile import summarize
from gyaradax.performance.report import render
from gyaradax.performance.study import from_solver

study = from_solver(solver, PEAKS["h200"])
summarize(study)
Path("study.html").write_text(render(study))
```

To test a scheduling hypothesis independently, describe each operation with `gyaradax.performance.model.Work` and call `stage(operations, device)`. Name buffers consistently across operations. Give separately observable versions distinct names. Charge only additional loads to `extra_reads`. Verify a proposed saving against a trace of the implemented kernel.
