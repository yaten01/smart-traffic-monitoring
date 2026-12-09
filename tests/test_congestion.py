import pytest

from src.congestion import (
    CongestionThresholds,
    DensityReading,
    RoadRegion,
    average_readings,
    classify_congestion,
    measure_density,
)

THRESHOLDS = CongestionThresholds(
    moderate_occupancy=0.10, high_occupancy=0.25, moderate_vehicles=5, high_vehicles=10
)


@pytest.mark.parametrize(
    "vehicles, occupancy, expected",
    [
        (0, 0.0, "Low"),
        (4, 0.09, "Low"),
        (5, 0.0, "Moderate"),  # count threshold is inclusive
        (0, 0.10, "Moderate"),  # occupancy threshold is inclusive
        (9, 0.24, "Moderate"),
        (10, 0.0, "High"),
        (0, 0.25, "High"),
        (2, 0.30, "High"),  # the higher of the two measures wins
        (12, 0.02, "High"),
    ],
)
def test_classification_levels(vehicles, occupancy, expected):
    assert classify_congestion(DensityReading(vehicles, occupancy), THRESHOLDS) == expected


def test_default_thresholds_are_valid():
    assert classify_congestion(DensityReading(0, 0), CongestionThresholds()) == "Low"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"moderate_occupancy": 0.3, "high_occupancy": 0.2},
        {"moderate_occupancy": 0.0},
        {"high_occupancy": 1.5},
        {"moderate_vehicles": 10, "high_vehicles": 5},
        {"moderate_vehicles": 0},
    ],
)
def test_invalid_thresholds_are_rejected(kwargs):
    with pytest.raises(ValueError):
        CongestionThresholds(**kwargs)


def test_region_must_have_positive_size():
    with pytest.raises(ValueError):
        RoadRegion(10, 10, 10, 50)


@pytest.mark.parametrize("top", [-0.1, 1.0, 2.0])
def test_region_top_fraction_must_be_valid(top):
    with pytest.raises(ValueError):
        RoadRegion.from_top_fraction(640, 480, top)


def test_region_from_top_fraction():
    region = RoadRegion.from_top_fraction(200, 100, 0.5)
    assert (region.x1, region.y1, region.x2, region.y2) == (0, 50, 200, 100)
    assert region.area == 200 * 50


def test_density_counts_only_vehicles_whose_centre_is_inside():
    region = RoadRegion(0, 50, 200, 100)
    boxes = [(10, 60, 30, 80), (10, 0, 30, 20)]  # second box is above the region
    reading = measure_density(boxes, region)
    assert reading.vehicles_in_region == 1


def test_occupancy_is_covered_area_over_region_area():
    region = RoadRegion(0, 0, 100, 100)
    reading = measure_density([(0, 0, 50, 20)], region)  # 1000 of 10000
    assert reading.occupancy == pytest.approx(0.10)


def test_box_partly_outside_region_is_clipped():
    region = RoadRegion(0, 0, 100, 100)
    reading = measure_density([(80, 0, 120, 10)], region)  # only 20x10 is inside
    assert reading.occupancy == pytest.approx(200 / 10000)


def test_occupancy_is_capped_at_one():
    region = RoadRegion(0, 0, 10, 10)
    boxes = [(0, 0, 10, 10)] * 3
    assert measure_density(boxes, region).occupancy == 1.0


def test_empty_frame_gives_zero_density():
    assert measure_density([], RoadRegion(0, 0, 10, 10)) == DensityReading(0.0, 0.0)


def test_average_of_readings():
    averaged = average_readings([DensityReading(2, 0.1), DensityReading(4, 0.3)])
    assert averaged.vehicles_in_region == pytest.approx(3)
    assert averaged.occupancy == pytest.approx(0.2)


def test_average_of_nothing_is_zero():
    assert average_readings([]) == DensityReading(0.0, 0.0)
