"""Analytic geometry models by name.

A model supplies only its continuous geometry on the parallel grid. Grids,
topology, tensors and the final dict are shared, see
:func:`gyaradax.geometry.geom.create_geometry`.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol

from gyaradax.geometry.circular import CircularGeometryModel, SAlphaGeometryModel
from gyaradax.geometry.miller import MillerGeometryModel


class ContinuousGeometryModel(Protocol):
    """Geometry model that supplies the continuous geometry before shared assembly."""

    name: str

    def continuous_geometry(
        self,
        *,
        sgrid: Any,
        q: float,
        shat: float,
        eps: float,
        nperiod: int,
        signB: float,
        signJ: float,
        model_params: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Continuous geometry fields of the model on the parallel grid.

        Args:
            sgrid: Parallel grid.
            q: Safety factor.
            shat: Magnetic shear.
            eps: Inverse aspect ratio.
            nperiod: Poloidal turns parameter.
            signB: Sign of the magnetic field.
            signJ: Sign of the Jacobian.
            model_params: Model shape parameters.

        Returns:
            Dict of the continuous geometry fields.
        """
        ...


_MODELS: dict[str, ContinuousGeometryModel] = {
    model.name: model
    for model in (CircularGeometryModel(), SAlphaGeometryModel(), MillerGeometryModel())
}


def get_geometry_model(name: str) -> ContinuousGeometryModel:
    """Return the analytic geometry model of a ``geom_type``."""
    return _MODELS[name]
