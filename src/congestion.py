"""Traffic density estimation and congestion classification.

The estimate uses two simple, explainable measures inside a road region:
  * how many vehicles are in the region, and
  * how much of the region's area their bounding boxes cover (occupancy).

Both are compared with configurable thresholds and the higher level wins. This
is a rough indicator for a single camera view, not a validated traffic measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

Box = tuple[float, float, float, float]
LEVELS = ("Low", "Moderate", "High")


@dataclass(frozen=True)
class CongestionThresholds:
    moderate_occupancy: float = 0.10  # fraction of the road region covered by vehicles
    high_occupancy: float = 0.25
    moderate_vehicles: float = 6  # vehicles inside the road region
    high_vehicles: float = 12

    def __post_init__(self) -> None:
        if not 0 < self.moderate_occupancy < self.high_occupancy <= 1:
            raise ValueError("Occupancy thresholds must satisfy 0 < moderate < high <= 1.")
        if not 0 < self.moderate_vehicles < self.high_vehicles:
            raise ValueError("Vehicle thresholds must satisfy 0 < moderate < high.")


@dataclass(frozen=True)
class RoadRegion:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Road region must have a positive width and height.")

    @classmethod
    def from_top_fraction(cls, frame_width: int, frame_height: int, top_fraction: float) -> "RoadRegion":
        """Full-width region from `top_fraction` of the frame height down to the bottom."""
        if not 0.0 <= top_fraction < 1.0:
            raise ValueError("Road region top must be at least 0 and less than 1.")
        return cls(0.0, frame_height * top_fraction, float(frame_width), float(frame_height))

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def contains(self, point: tuple[float, float]) -> bool:
        return self.x1 <= point[0] <= self.x2 and self.y1 <= point[1] <= self.y2

    def overlap_area(self, box: Box) -> float:
        width = min(box[2], self.x2) - max(box[0], self.x1)
        height = min(box[3], self.y2) - max(box[1], self.y1)
        return max(width, 0.0) * max(height, 0.0)


@dataclass(frozen=True)
class DensityReading:
    vehicles_in_region: float  # fractional once readings are averaged
    occupancy: float  # 0-1


def measure_density(boxes: Sequence[Box], region: RoadRegion) -> DensityReading:
    """Count vehicles whose centre is in the region and estimate area occupancy.

    Overlapping boxes are counted twice in the area sum, so occupancy is approximate.
    """
    inside = sum(
        region.contains(((x1 + x2) / 2, (y1 + y2) / 2)) for x1, y1, x2, y2 in boxes
    )
    covered = sum(region.overlap_area(box) for box in boxes)
    return DensityReading(float(inside), min(covered / region.area, 1.0))


def average_readings(readings: Sequence[DensityReading]) -> DensityReading:
    """Mean of recent readings; smooths out single-frame detection flicker."""
    if not readings:
        return DensityReading(0.0, 0.0)
    count = len(readings)
    return DensityReading(
        sum(r.vehicles_in_region for r in readings) / count,
        sum(r.occupancy for r in readings) / count,
    )


def _level_index(value: float, moderate: float, high: float) -> int:
    if value >= high:
        return 2
    if value >= moderate:
        return 1
    return 0


def classify_congestion(reading: DensityReading, thresholds: CongestionThresholds) -> str:
    """Return 'Low', 'Moderate' or 'High' (the higher of the occupancy and count levels)."""
    by_occupancy = _level_index(reading.occupancy, thresholds.moderate_occupancy, thresholds.high_occupancy)
    by_count = _level_index(reading.vehicles_in_region, thresholds.moderate_vehicles, thresholds.high_vehicles)
    return LEVELS[max(by_occupancy, by_count)]
