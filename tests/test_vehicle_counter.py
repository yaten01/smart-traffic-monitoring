import pytest

from src.tracker import Track
from src.vehicle_counter import CountingLine, VehicleCounter

CAR, MOTORCYCLE, BUS, TRUCK = 2, 3, 5, 7


def make_track(track_id: int, x: float, y: float, class_id: int = CAR) -> Track:
    """A 10x10 box centred on (x, y)."""
    return Track(track_id, (x - 5, y - 5, x + 5, y + 5), 0.9, class_id)


@pytest.fixture
def line() -> CountingLine:
    return CountingLine((0, 100), (200, 100))  # left to right at y=100


def run_path(counter: VehicleCounter, track_id: int, points, class_id: int = CAR, start_frame: int = 0):
    events = []
    for offset, (x, y) in enumerate(points):
        events += counter.update([make_track(track_id, x, y, class_id)], start_frame + offset)
    return events


def test_vehicle_moving_down_is_counted_once(line):
    counter = VehicleCounter(line)
    events = run_path(counter, 1, [(50, 80), (50, 95), (50, 110), (50, 130)])
    assert [e.direction for e in events] == ["down"]
    assert counter.total == 1


def test_vehicle_moving_up_is_counted_as_up(line):
    counter = VehicleCounter(line)
    events = run_path(counter, 1, [(50, 130), (50, 105), (50, 90)])
    assert [e.direction for e in events] == ["up"]


def test_vehicle_that_never_reaches_the_line_is_not_counted(line):
    counter = VehicleCounter(line)
    run_path(counter, 1, [(50, 10), (50, 40), (50, 90)])
    assert counter.total == 0


def test_direction_filter_ignores_opposite_direction(line):
    counter = VehicleCounter(line, direction="down")
    run_path(counter, 1, [(50, 130), (50, 90)])  # moving up
    assert counter.total == 0
    run_path(counter, 2, [(60, 90), (60, 130)])  # moving down
    assert counter.total == 1


def test_vehicle_crossing_back_and_forth_is_counted_only_once(line):
    counter = VehicleCounter(line)
    run_path(counter, 1, [(50, 90), (50, 110), (50, 90), (50, 110), (50, 90)])
    assert counter.total == 1


def test_repeated_frame_does_not_double_count(line):
    counter = VehicleCounter(line)
    counter.update([make_track(1, 50, 90)], 0)
    first = counter.update([make_track(1, 50, 110)], 1)
    repeated = counter.update([make_track(1, 50, 110)], 1)  # same frame index again
    assert len(first) == 1
    assert repeated == []
    assert counter.total == 1


def test_counted_vehicle_is_not_recounted_after_being_forgotten(line):
    counter = VehicleCounter(line, max_missing_frames=5)
    run_path(counter, 1, [(50, 90), (50, 110)])
    # The track disappears long enough for its position state to be dropped...
    for frame in range(2, 20):
        counter.update([], frame)
    # ...then reappears and crosses again with the same ID.
    run_path(counter, 1, [(50, 90), (50, 110)], start_frame=20)
    assert counter.total == 1


def test_counts_are_kept_per_vehicle_class(line):
    counter = VehicleCounter(line)
    run_path(counter, 1, [(20, 90), (20, 110)], CAR)
    run_path(counter, 2, [(40, 90), (40, 110)], CAR)
    run_path(counter, 3, [(60, 90), (60, 110)], BUS)
    run_path(counter, 4, [(80, 90), (80, 110)], TRUCK)
    run_path(counter, 5, [(100, 90), (100, 110)], MOTORCYCLE)
    assert counter.counts == {"car": 2, "motorcycle": 1, "bus": 1, "truck": 1}
    assert counter.total == 5


def test_several_vehicles_in_one_frame(line):
    counter = VehicleCounter(line)
    counter.update([make_track(1, 30, 90), make_track(2, 150, 90)], 0)
    events = counter.update([make_track(1, 30, 110), make_track(2, 150, 110)], 1)
    assert {e.track_id for e in events} == {1, 2}


def test_unselected_class_is_not_counted(line):
    counter = VehicleCounter(line, class_names=["car"])
    run_path(counter, 1, [(50, 90), (50, 110)], BUS)
    assert counter.total == 0


def test_vehicle_passing_beside_a_short_line_is_not_counted():
    short_line = CountingLine((0, 100), (50, 100))
    counter = VehicleCounter(short_line)
    run_path(counter, 1, [(150, 90), (150, 110)])  # crosses the line's extension only
    assert counter.total == 0


def test_vehicle_that_touches_the_line_without_crossing_is_not_counted(line):
    counter = VehicleCounter(line)
    run_path(counter, 1, [(50, 90), (50, 100), (50, 90)])
    assert counter.total == 0


def test_vehicle_that_stops_on_the_line_and_continues_is_counted(line):
    counter = VehicleCounter(line)
    run_path(counter, 1, [(50, 90), (50, 100), (50, 110)])
    assert counter.total == 1


def test_diagonal_line_counts_a_crossing():
    diagonal = CountingLine((0, 0), (100, 100))
    counter = VehicleCounter(diagonal)
    run_path(counter, 1, [(80, 20), (20, 80)])
    assert counter.total == 1


# --- invalid configuration ---------------------------------------------------------------


def test_line_with_identical_end_points_is_rejected():
    with pytest.raises(ValueError):
        CountingLine((10, 10), (10, 10))


@pytest.mark.parametrize("position", [0, 1, -0.2, 1.5])
def test_horizontal_line_position_must_be_inside_the_frame(position):
    with pytest.raises(ValueError):
        CountingLine.horizontal(640, 480, position)


def test_invalid_direction_is_rejected(line):
    with pytest.raises(ValueError):
        VehicleCounter(line, direction="sideways")


def test_empty_class_list_is_rejected(line):
    with pytest.raises(ValueError):
        VehicleCounter(line, class_names=[])


def test_unknown_class_name_is_rejected(line):
    with pytest.raises(ValueError):
        VehicleCounter(line, class_names=["car", "tractor"])


def test_non_positive_missing_frame_limit_is_rejected(line):
    with pytest.raises(ValueError):
        VehicleCounter(line, max_missing_frames=0)
