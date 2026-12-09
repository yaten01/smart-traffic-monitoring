"""Turns raw processing output (crossing events, per-frame samples) into statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from src.congestion import LEVELS
from src.vehicle_counter import CrossingEvent


@dataclass(frozen=True)
class FrameSample:
    """Smoothed density measurement for one processed frame."""

    frame_index: int
    time_s: float
    vehicles_in_region: float
    occupancy: float  # 0-1
    congestion: str


@dataclass(frozen=True)
class TrafficSummary:
    total_count: int
    counts_by_class: dict[str, int]
    congestion_share: dict[str, float]  # percent of processed frames at each level
    final_congestion: str
    dominant_congestion: str
    average_fps: float
    processed_frames: int
    duration_s: float


def events_to_dataframe(events: Sequence[CrossingEvent], fps: float) -> pd.DataFrame:
    rows = [
        {
            "frame_index": e.frame_index,
            "time_s": round(e.frame_index / fps, 3),
            "track_id": e.track_id,
            "vehicle_class": e.class_name,
            "direction": e.direction,
        }
        for e in events
    ]
    columns = ["frame_index", "time_s", "track_id", "vehicle_class", "direction"]
    return pd.DataFrame(rows, columns=columns)


def samples_to_dataframe(samples: Sequence[FrameSample]) -> pd.DataFrame:
    columns = ["frame_index", "time_s", "vehicles_in_region", "occupancy", "congestion"]
    rows = [
        (s.frame_index, s.time_s, s.vehicles_in_region, s.occupancy, s.congestion) for s in samples
    ]
    return pd.DataFrame(rows, columns=columns)


def _interval_count(duration_s: float, interval_s: float, last_bin: int) -> int:
    return max(math.ceil(duration_s / interval_s), last_bin + 1, 1)


def counts_per_interval(
    events_df: pd.DataFrame, duration_s: float, interval_s: float, class_names: Sequence[str]
) -> pd.DataFrame:
    """Vehicles counted in each time interval, by class. Empty intervals are kept as zeros."""
    if interval_s <= 0:
        raise ValueError("Interval length must be positive.")
    bins = (events_df["time_s"] // interval_s).astype(int) if len(events_df) else pd.Series(dtype=int)
    n_intervals = _interval_count(duration_s, interval_s, int(bins.max()) if len(bins) else 0)

    table = pd.DataFrame(0, index=range(n_intervals), columns=list(class_names))
    for class_name in class_names:
        per_bin = bins[events_df["vehicle_class"] == class_name].value_counts()
        table.loc[per_bin.index, class_name] = per_bin.values
    table.insert(0, "interval_start_s", table.index * interval_s)
    table.insert(1, "interval_end_s", (table.index + 1) * interval_s)
    table.insert(2, "total_count", table[list(class_names)].sum(axis=1))
    return table.reset_index(drop=True)


def _dominant_level(levels: pd.Series) -> str:
    """Most frequent level; on a tie the higher level wins."""
    if levels.empty:
        return LEVELS[0]
    counts = levels.value_counts()
    best = counts.max()
    tied = [level for level in LEVELS if counts.get(level, 0) == best]
    return tied[-1]


def density_per_interval(samples_df: pd.DataFrame, n_intervals: int, interval_s: float) -> pd.DataFrame:
    """Mean density and dominant congestion level per interval."""
    rows = []
    bins = (samples_df["time_s"] // interval_s).astype(int)
    for index in range(n_intervals):
        chunk = samples_df[bins == index]
        rows.append(
            {
                "mean_vehicles_in_region": round(float(chunk["vehicles_in_region"].mean()), 2) if len(chunk) else 0.0,
                "mean_occupancy_percent": round(float(chunk["occupancy"].mean()) * 100, 2) if len(chunk) else 0.0,
                "congestion_level": _dominant_level(chunk["congestion"]),
            }
        )
    return pd.DataFrame(rows)


def build_interval_report(
    events_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    duration_s: float,
    interval_s: float,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """One row per time interval: counts by class plus density. This is the CSV export."""
    counts = counts_per_interval(events_df, duration_s, interval_s, class_names)
    density = density_per_interval(samples_df, len(counts), interval_s)
    return pd.concat([counts, density], axis=1)


def summarize(
    events_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    class_names: Sequence[str],
    average_fps: float,
    duration_s: float,
) -> TrafficSummary:
    counts_by_class = {
        name: int((events_df["vehicle_class"] == name).sum()) for name in class_names
    }
    total_frames = len(samples_df)
    share = {
        level: (round(100 * float((samples_df["congestion"] == level).sum()) / total_frames, 1) if total_frames else 0.0)
        for level in LEVELS
    }
    return TrafficSummary(
        total_count=sum(counts_by_class.values()),
        counts_by_class=counts_by_class,
        congestion_share=share,
        final_congestion=str(samples_df["congestion"].iloc[-1]) if total_frames else LEVELS[0],
        dominant_congestion=_dominant_level(samples_df["congestion"]),
        average_fps=average_fps,
        processed_frames=total_frames,
        duration_s=duration_s,
    )


def downsample_for_chart(samples_df: pd.DataFrame, max_points: int = 2000) -> pd.DataFrame:
    """Keep every n-th row so long videos do not produce huge charts."""
    if len(samples_df) <= max_points:
        return samples_df
    step = math.ceil(len(samples_df) / max_points)
    return samples_df.iloc[::step]


def to_csv_bytes(dataframe: pd.DataFrame) -> bytes:
    return dataframe.to_csv(index=False).encode("utf-8")
