# Backend and kernel work

The objective is steady-state time per step and device memory on production physics. Use the `gyaradax-kernels` skill for the procedure.

## Memory

GPU memory limits the grids we can run, so treat it as equal to speed.

- Flag every additional GPU allocation introduced or discovered during backend work. Report its purpose, per-device size, lifetime and whether it can reuse existing storage. Eliminate duplicate buffers.
- Never allocate scratch proportional to the full distribution when a bounded tile works. Do not key caches so that each stream, grid or precision keeps its own copy.
- For fused solver changes, check the compiled buffer assignments as well as allocations made inside CUDA kernels or libraries. Distinguish compiler temporary storage from device memory retained outside XLA.

## Design

- Extend the shared C++20 stencil framework (types, schedules, launch code). A new variant is a new specialization, not a new kernel with its own logic.
- Kernels must hold across grids, species counts, field combinations (electrostatic, A∥, B∥, both), collisions and damping forms. Derive tile sizes from the grid and device limits. No magic numbers.
- Resolve choices at compile time. Avoid runtime dispatch in the kernel body.
- Check registers, spills and shared memory for every supported architecture, not only the GPU at hand.
- FLOPs are cheaper than DRAM traffic. Algebraic rewrites are allowed when the discrete operator stays the same or the change is justified.
- Profile the stencil, not the whole run, when the question is about the stencil.
- A replacement must beat the implementation it replaces on the grids that use it. Measure that early, then remove the old one.
- Rebuild the library after changing kernels or FFI signatures. Never overwrite a `.so` that a running process has loaded.
