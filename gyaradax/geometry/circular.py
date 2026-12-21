"""Circular (Lapillonne) and s-alpha analytic geometry models."""

from __future__ import annotations

from typing import Any, Mapping

from gyaradax.geometry.lapillonne import _circular_geometry, _poloidal_angle


class _CircularFamilyModel:
    """Continuous geometry of the circular family, selected by ``name``."""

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
        """Continuous circular or s-alpha geometry on the parallel grid."""
        theta = _poloidal_angle(sgrid, eps, geom_type=self.name)
        return _circular_geometry(
            theta,
            q,
            shat,
            eps,
            signB=signB,
            signJ=signJ,
            geom_type=self.name,
        )


class CircularGeometryModel(_CircularFamilyModel):
    """Lapillonne circular geometry (``geom_type='circ'``)."""

    name = "circ"


class SAlphaGeometryModel(_CircularFamilyModel):
    """s-alpha geometry (``geom_type='s-alpha'``)."""

    name = "s-alpha"
