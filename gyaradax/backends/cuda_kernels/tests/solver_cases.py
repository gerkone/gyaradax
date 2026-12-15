"""Identical initial states for CUDA binary and Python setup comparisons."""


def benchmark_case(case: str):
    from gyaradax.core.jax_config import enable_x64
    from tests.support.cases import noisy_case

    enable_x64()

    options: dict[str, object] = dict(
        non_linear=False, adaptive_dt=False, fused_linear=True, disp_par_conserve=0
    )
    grid = dict(nvpar=32, nmu=8, ns=16, nkx=85, nky=32)
    match case:
        case "curvature" | "upwind":
            grid.update(nvpar=16, ns=18, nkx=43, nky=16)
            options.update(
                parallel_closure="sbp_4_2_linked",
                sbp_damping=case,
                nlapar=True,
                nlbpar=True,
                beta=0.01,
                disp_par_conserve=2,
            )
        case "ds":
            options.update(linear_arith="ds")
        case "collisions":
            options.update(collisions=True, coll_freq=1e-3)
        case "nonlinear":
            options.update(non_linear=True)
        case "es":
            pass
        case _:
            raise ValueError(case)
    return noisy_case(
        "kinetic/nonlinear/benchmark.yaml", grid, options, backend="cuda", mixed_precision=False
    )
