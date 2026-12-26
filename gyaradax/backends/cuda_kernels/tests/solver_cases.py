"""Identical initial states for CUDA binary and Python setup comparisons."""


def benchmark_case(case: str, *, shape=None, collisions=False):
    from gyaradax.core.jax_config import enable_x64
    from tests.support.cases import noisy_case

    enable_x64()

    options: dict[str, object] = dict(
        parallel_closure="native",
        non_linear=False,
        adaptive_dt=False,
        fused_linear=True,
        disp_par_conserve=0,
    )
    sbp = case in ("curvature", "upwind")
    nvpar, nmu, ns, nkx, nky = shape or ((16, 8, 18, 43, 16) if sbp else (32, 8, 16, 85, 32))
    grid = dict(nvpar=nvpar, nmu=nmu, ns=ns, nkx=nkx, nky=nky)
    if case == "collisions" or collisions:
        options.update(collisions=True, coll_freq=1e-3)
    match case:
        case "curvature" | "upwind":
            options.update(
                parallel_closure="sbp_4_2_linked",
                sbp_damping=case,
                nlapar=True,
                nlbpar=True,
                beta=0.01,
                disp_par_conserve=2,
            )
        case "em":
            options.update(nlapar=True, nlbpar=True, beta=0.01, disp_par_conserve=2)
        case "ds":
            options.update(linear_arith="ds")
        case "nonlinear":
            options.update(non_linear=True)
        case "es" | "collisions":
            pass
        case _:
            raise ValueError(case)
    return noisy_case(
        "kinetic/nonlinear/benchmark.yaml", grid, options, backend="cuda", mixed_precision=False
    )
