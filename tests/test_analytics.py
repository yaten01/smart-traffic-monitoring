import pandas as pd
import pytest

from src import analytics
from src.analytics import FrameSample
from src.vehicle_counter import CrossingEvent

CLASSES = ["car", "motorcycle", "bus", "truck"]
FPS = 10.0


def make_events() -> pd.DataFrame:
    events = [
        CrossingEvent(5, 1, "car", "down"),  # t = 0.5 s
        CrossingEvent(8, 2, "bus", "down"),  # t = 0.8 s
        CrossingEvent(25, 3, "car", "up"),  # t = 2.5 s
    ]
    return analytics.events_to_dataframe(events, FPS)


def make_samples(levels_by_frame: list[str]) -> pd.DataFrame:
    samples = [FrameSample(i, i / FPS, 3.0, 0.1, level) for i, level in enumerate(levels_by_frame)]
    return analytics.samples_to_dataframe(samples)


def test_events_dataframe_converts_frames_to_seconds():
    events_df = make_events()
    assert list(events_df["time_s"]) == [0.5, 0.8, 2.5]
    assert list(events_df["vehicle_class"]) == ["car", "bus", "car"]


def test_counts_per_interval_by_class_with_empty_intervals_kept():
    table = analytics.counts_per_interval(make_events(), duration_s=5.0, interval_s=1.0, class_names=CLASSES)
    assert len(table) == 5
    assert list(table["total_count"]) == [2, 0, 1, 0, 0]
    assert list(table["car"]) == [1, 0, 1, 0, 0]
    assert list(table["bus"]) == [1, 0, 0, 0, 0]
    assert list(table["interval_start_s"]) == [0, 1, 2, 3, 4]


def test_counts_per_interval_with_no_events():
    empty = analytics.events_to_dataframe([], FPS)
    table = analytics.counts_per_interval(empty, duration_s=3.0, interval_s=1.0, class_names=CLASSES)
    assert len(table) == 3
    assert table["total_count"].sum() == 0


def test_interval_length_must_be_positive():
    with pytest.raises(ValueError):
        analytics.counts_per_interval(make_events(), 5.0, 0, CLASSES)


def test_interval_report_combines_counts_and_density():
    levels = ["Low"] * 10 + ["High"] * 10 + ["Moderate"] * 10
    report = analytics.build_interval_report(make_events(), make_samples(levels), 3.0, 1.0, CLASSES)
    assert list(report["congestion_level"]) == ["Low", "High", "Moderate"]
    assert list(report["total_count"]) == [2, 0, 1]
    assert report["mean_occupancy_percent"].iloc[0] == pytest.approx(10.0)


def test_dominant_level_prefers_the_higher_level_on_a_tie():
    levels = ["Low"] * 5 + ["High"] * 5
    report = analytics.build_interval_report(
        analytics.events_to_dataframe([], FPS), make_samples(levels), 1.0, 1.0, CLASSES
    )
    assert report["congestion_level"].iloc[0] == "High"


def test_summary_values():
    levels = ["Low"] * 6 + ["High"] * 4
    summary = analytics.summarize(make_events(), make_samples(levels), CLASSES, average_fps=12.5, duration_s=1.0)
    assert summary.total_count == 3
    assert summary.counts_by_class == {"car": 2, "motorcycle": 0, "bus": 1, "truck": 0}
    assert summary.congestion_share == {"Low": 60.0, "Moderate": 0.0, "High": 40.0}
    assert summary.final_congestion == "High"
    assert summary.dominant_congestion == "Low"
    assert summary.average_fps == 12.5


def test_downsampling_limits_chart_points():
    samples = make_samples(["Low"] * 5000)
    reduced = analytics.downsample_for_chart(samples, max_points=1000)
    assert len(reduced) <= 1000
    assert len(analytics.downsample_for_chart(samples.head(10), max_points=1000)) == 10


def test_csv_export_round_trip():
    report = analytics.build_interval_report(make_events(), make_samples(["Low"] * 30), 3.0, 1.0, CLASSES)
    text = analytics.to_csv_bytes(report).decode("utf-8")
    assert text.splitlines()[0].startswith("interval_start_s,interval_end_s,total_count")
    assert len(text.splitlines()) == 4
