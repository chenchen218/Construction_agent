"""Plan underlay metadata (image/PDF placed in world feet)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PlanUnderlay:
    """A background plan sheet mapped into world coordinates.

    The raster itself lives on the canvas (QImage); this model stores placement.
    """

    source_path: str
    width_ft: float
    height_ft: float
    origin_x: float = 0.0
    origin_y: float = 0.0
    opacity: float = 0.55
    layer_id: str = "plans"

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            self.origin_x,
            self.origin_y,
            self.origin_x + self.width_ft,
            self.origin_y + self.height_ft,
        )
