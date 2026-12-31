"""Bind a run's execution settings to prepared numerical coefficients."""

import logging
from typing import TYPE_CHECKING

from jax import devices

from gyaradax.backends._jax import JAXOps
from gyaradax.backends.ops import SolverOps, warn_once
from gyaradax.core.config import Backend
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre
from gyaradax.sharding import build_mesh

if TYPE_CHECKING:
    from gyaradax.backends._cuda import CUDAOps

log = logging.getLogger(__name__)


def _load_cuda_backend():
    from gyaradax.backends._cuda import CUDAOps
    from gyaradax.backends.cuda.library import is_available

    return CUDAOps, is_available


def _select_backend(backend: Backend) -> type[JAXOps] | type["CUDAOps"]:
    match backend:
        case Backend.JAX:
            return JAXOps
        case Backend.AUTO | Backend.CUDA:
            if not any(d.platform == "gpu" for d in devices()):
                if backend == Backend.CUDA:
                    raise RuntimeError("backend='cuda' but no GPU found")
                return JAXOps
        case _:
            raise ValueError(f"Unknown backend: {backend!r}")

    try:
        cuda, available = _load_cuda_backend()
    except ImportError as exc:
        if backend == Backend.CUDA:
            raise RuntimeError("backend='cuda' but CUDA backend could not be imported") from exc
        warn_once(log, f"backend 'auto' runs JAX on a GPU: CUDA import failed ({exc})")
        return JAXOps

    if available():
        return cuda
    if backend == Backend.CUDA:
        raise RuntimeError("backend='cuda' but extensions not compiled")
    warn_once(log, "backend 'auto' runs JAX on a GPU: the CUDA library is not built")
    return JAXOps


def create_ops(pre: GKPre, params: GKParams) -> SolverOps:
    """Bind the same backend, FFT settings and mesh for every solver entry point."""
    settings = params.execution
    if pre.sbp is not None and pre.sbp.projected is not None and settings.backend is not Backend.JAX:
        raise ValueError("Projected SBP curvature coefficients require backend='jax'")
    implementation = _select_backend(settings.backend)
    mesh = build_mesh(settings)
    log.info("Backend: %s", implementation.__name__)
    if issubclass(implementation, JAXOps):
        return JAXOps(pre, mixed_precision=settings.mixed_precision, mesh=mesh)
    return implementation(
        pre, mixed_precision=settings.mixed_precision, mesh=mesh, fused_bracket=settings.fused_bracket
    )
