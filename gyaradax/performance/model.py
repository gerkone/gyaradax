"""Cost accounting for a sequence of CUDA launches. All byte counts are logical."""

import math
from dataclasses import asdict, dataclass, field, fields


@dataclass(frozen=True, slots=True)
class Device:
    name: str
    fp64_tflops: float
    hbm_gbs: float
    sm: int
    shared_sm: int
    shared_block: int
    reserved: int
    tensor_tflops: float | None = None
    l2_gbs: float | None = None
    shared_gbs: float | None = None
    threads_sm: int | None = None

    def __post_init__(self):
        for key in ("fp64_tflops", "hbm_gbs", "tensor_tflops", "l2_gbs", "shared_gbs"):
            value = getattr(self, key)
            if value is None and key not in ("fp64_tflops", "hbm_gbs"):
                continue
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {key}")
        if self.threads_sm is not None and (self.threads_sm <= 0 or self.threads_sm % 32):
            raise ValueError("Invalid thread capacity")
        if self.sm < 80 or not 0 < self.shared_block <= self.shared_sm or self.reserved < 0:
            raise ValueError("invalid CUDA architecture or shared memory limits")

    @classmethod
    def from_dict(cls, data):
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


PEAKS = {
    name: Device(f"{name.upper()} SXM", 34, bw, 90, 228 * 1024, 227 * 1024, 1024, 67)
    for name, bw in (("h100", 3350), ("h200", 4800))
}


@dataclass(frozen=True, slots=True)
class Work:
    """One operation, possibly batched across several launches. Array keys identify the same storage across adjacent kernels.

    Extra accesses count known reloads in addition to the unique footprint.
    Shared traffic counts transferred bytes, distinct from launch allocation.
    """

    name: str
    flops: dict[str, int]
    reads: dict[str, int]
    writes: dict[str, int]
    extra_reads: dict[str, int] = field(default_factory=dict)
    extra_writes: dict[str, int] = field(default_factory=dict)
    shared_bytes: int = 0
    notes: tuple[str, ...] = ()
    tensor_flops: int = 0
    extra_flops: dict[str, int] = field(default_factory=dict)
    extra_tensor_flops: int = 0
    launches: int = 1

    def __post_init__(self):
        if self.launches < 1:
            raise ValueError("Expected at least one launch")
        for counts in (
            self.flops,
            self.reads,
            self.writes,
            self.extra_reads,
            self.extra_writes,
            self.extra_flops,
        ):
            if any(v < 0 for v in counts.values()):
                raise ValueError(f"negative work count in {self.name}")
        if min(self.shared_bytes, self.tensor_flops, self.extra_tensor_flops) < 0:
            raise ValueError(f"negative work count in {self.name}")


def _roof(device, scalar, tensor, hbm, shared=0, l2=0):
    times = {"fp64": scalar / (1000 * device.fp64_tflops), "hbm": hbm / device.hbm_gbs}
    if tensor and device.tensor_tflops:
        times["tensor"] = tensor / (1000 * device.tensor_tflops)
    if shared and device.shared_gbs:
        times["shared"] = shared / device.shared_gbs
    if l2 and device.l2_gbs:
        times["l2"] = l2 / device.l2_gbs
    return {
        "ns": max(times.values()),
        "limiting": max(times, key=times.get),
        "components_ns": times,
    }


def estimate(work: Work, device: Device):
    """Report separate perfect-reuse and all-counted-requests-miss scenarios."""
    unique = sum(work.reads.values()) + sum(work.writes.values())
    requested = unique + sum(work.extra_reads.values()) + sum(work.extra_writes.values())
    useful = sum(work.flops.values())
    scalar = useful + sum(work.extra_flops.values())
    tensor = work.tensor_flops + work.extra_tensor_flops
    return dict(
        **asdict(work),
        unique_bytes=unique,
        requested_bytes=requested,
        useful_flops=useful + work.tensor_flops,
        scheduled_flops=scalar + tensor,
        reuse=_roof(device, useful, work.tensor_flops, unique),
        schedule=_roof(device, scalar, tensor, unique, work.shared_bytes, requested),
        uncached=_roof(device, scalar, tensor, requested, work.shared_bytes, requested),
        tensor_ceiling_missing=bool(tensor and not device.tensor_tflops),
    )


def stage(kernels: list[Work], device: Device):
    """Perfect fusion experiment. Assume nested input slices and private intermediates.

    A read following production of that array is internal. Externally observed
    outputs that are also read later must be given distinct versioned keys.
    """
    inputs, outputs = {}, {}
    produced = set()
    for work in kernels:
        for name, size in work.reads.items():
            if name in outputs:
                del outputs[name]
            elif name not in produced:
                inputs[name] = max(inputs.get(name, 0), size)
        outputs.update(work.writes)
        produced.update(work.writes)
    fused = _roof(
        device,
        sum(sum(w.flops.values()) for w in kernels),
        sum(w.tensor_flops for w in kernels),
        sum(inputs.values()) + sum(outputs.values()),
    )
    rows = [estimate(w, device) for w in kernels]
    return dict(
        kernels=rows,
        fused_inputs=inputs,
        fused_outputs=outputs,
        fused_ns=fused["ns"],
        **{f"{k}_ns": sum(row[k]["ns"] for row in rows) for k in ("reuse", "schedule", "uncached")},
    )
