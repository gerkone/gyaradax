"""Build the four stage descriptions once, independently of numerical execution."""

import math
from dataclasses import asdict, replace

from gyaradax.core.config import LinearArithmetic

from .composition import explore
from .model import Device, stage
from .native import native_plan
from .sbp import sbp_plan


def _native_stages(shape, params, pre, device):
    manifest, work, notes = native_plan(shape, params, pre, device)
    kernel = work[-1]
    first = dict(kernel.reads)
    previous = first.pop("prev")
    accumulator = first.pop("acc")
    extra = dict(kernel.extra_reads, prev_alias=previous)
    if "g" in first:
        extra["acc_alias"] = accumulator
    else:
        first["g"] = accumulator
    initial = replace(kernel, reads=first, extra_reads=extra)
    last = dict(kernel.reads)
    del last["prev"]
    flops = dict(kernel.flops)
    flops["RK updates"] = 4 * math.prod(shape)
    final = replace(kernel, reads=last, flops=flops, writes={"acc_out": kernel.writes["acc_out"]})
    return manifest, [[*work[:-1], initial], work, work, [*work[:-1], final]], notes


def analyze(
    shape, params, pre, device: Device, *, compiler=None, min_blocks=1, exclude_spills=False
):
    """Model the single-device CUDA plan with the supplied solver coefficients."""
    ex = params.execution
    if ex.n_gpus_sp * ex.n_gpus_vp * ex.n_gpus_mu != 1:
        raise ValueError("Analysis requires one device")
    if params.physics.non_linear or ex.linear_arith != LinearArithmetic.FP64:
        raise ValueError("Analysis requires a linear FP64 case")
    shape = tuple(map(int, shape))
    if pre.sbp is not None:
        manifest, works, notes, sweep = sbp_plan(shape, params, pre, device)
        scheme = pre.sbp.damping.value
    else:
        manifest, works, notes = _native_stages(shape, params, pre, device)
        scheme = "native"
        sweep = None
    stages = [stage(w, device) for w in works]
    if any(k["tensor_ceiling_missing"] for s in stages for k in s["kernels"]):
        notes.append("Tensor rate missing. Timing models omit the FP64 tensor constraint.")
    totals = {
        key: sum(s[key] for s in stages)
        for key in ("fused_ns", "reuse_ns", "schedule_ns", "uncached_ns")
    }
    return {
        "composition": explore(
            manifest,
            works,
            device,
            shape,
            bool(params.nlapar),
            bool(params.nlbpar),
            sweep=sweep,
            compiler=compiler,
            min_blocks=min_blocks,
            exclude_spills=exclude_spills,
        ),
        "device": asdict(device),
        "scheme": scheme,
        "shape": shape,
        "closure": params.parallel_closure,
        "apar": bool(params.physics.nlapar),
        "bpar": bool(params.physics.nlbpar),
        "manifest": manifest,
        "stages": stages,
        "physics": {
            "adiabatic": bool(params.adiabatic_electrons),
            "beta": float(params.beta),
            "projection": int(params.disp_par_conserve),
            "collision_frequency": float(params.coll_freq) if params.coll_freq_override else None,
            "momentum_conservation": bool(params.coll_mom_conservation),
            "energy_conservation": bool(params.coll_ene_conservation),
        },
        "rk4": totals,
        "limitations": notes,
    }


def from_solver(solver, device: Device, **options):
    return analyze(solver.shape, solver.params, solver.pre, device, **options)
