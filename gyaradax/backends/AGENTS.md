# GPU memory

Flag every additional GPU allocation introduced or discovered during backend work. Report its purpose, per-device size, lifetime and whether it can reuse existing storage. Eliminate duplicate buffers. For fused solver changes, check the compiled buffer assignments as well as allocations made inside CUDA kernels or libraries. Distinguish compiler temporary storage from device memory retained outside XLA.
