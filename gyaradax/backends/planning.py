"""Static solver decisions. Plans contain no device buffers or backend imports."""

from dataclasses import dataclass
from enum import Enum, auto

from gyaradax.core.config import SBP, Backend, Execution, LinearArithmetic, Native


class RKStrategy(Enum):
    EXPLICIT = auto()
    NATIVE = auto()
    SBP = auto()


class LinearStrategy(Enum):
    JAX = auto()
    GENERAL = auto()
    ES = auto()
    DS = auto()
    SBP = auto()


class FieldStrategy(Enum):
    JAX = auto()
    MOMENTS = auto()
    SBP = auto()


class CollisionStrategy(Enum):
    OFF = auto()
    JAX = auto()
    CUDA = auto()
    FUSED = auto()


class BracketStrategy(Enum):
    OFF = auto()
    JAX = auto()
    V5 = auto()
    V6 = auto()
    PLANE = auto()


@dataclass(frozen=True, slots=True)
class BracketPlan:
    strategy: BracketStrategy
    mrad: int = 0
    mphi: int = 0
    reason: str | None = None

    def __str__(self) -> str:
        name = self.strategy.name.lower()
        if self.mrad and self.mphi:
            name += f" ({self.mrad} x {self.mphi})"
        return f"{name} ({self.reason})" if self.reason else name


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    rk: RKStrategy
    linear: LinearStrategy
    fields: FieldStrategy
    collisions: CollisionStrategy
    bracket: BracketPlan
    parallel: Native | SBP
    execution: Execution
    diagnostics: tuple[str, ...] = ()

    @property
    def precision(self) -> LinearArithmetic:
        return LinearArithmetic.DS if self.linear is LinearStrategy.DS else LinearArithmetic.FP64

    @property
    def mesh(self) -> tuple[int, int, int]:
        settings = self.execution
        return settings.n_gpus_sp, settings.n_gpus_vp, settings.n_gpus_mu

    @property
    def backend(self) -> Backend:
        return Backend.JAX if self.linear is LinearStrategy.JAX else Backend.CUDA

    def __str__(self) -> str:
        scheme = self.parallel.closure.value
        if isinstance(self.parallel, SBP):
            scheme += f" ({self.parallel.damping.value}, origin={self.parallel.origin.value})"
        bracket = str(self.bracket)
        if self.bracket.strategy is not BracketStrategy.OFF:
            bracket += " fp32" if self.execution.mixed_precision else " fp64"
        return (
            f"backend={self.backend.value}  parallel={scheme}  mesh={'x'.join(map(str, self.mesh))}\n"
            f"  linear={self.linear.name.lower()} ({self.precision.value})  "
            f"fields={self.fields.name.lower()}  rk={self.rk.name.lower()}  "
            f"collisions={self.collisions.name.lower()}  bracket={bracket}"
            + "".join(f"\n  {reason}" for reason in self.diagnostics)
        )
