"""Virtual-line vehicle counting based on tracked positions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from src.tracker import Track
from src.utils import VEHICLE_CLASSES

# "down" / "up" are relative to a line drawn from `start` to `end`. For a line that runs
# left to right, "down" means moving towards larger y (towards the bottom of the frame).
DIRECTIONS = ("both", "down", "up")


@dataclass(frozen=True)
class CountingLine:
    start: tuple[float, float]
    end: tuple[float, float]

    def __post_init__(self) -> None:
        if self.start == self.end:
            raise ValueError("The counting line needs two different end points.")

    @classmethod
    def horizontal(cls, frame_width: int, frame_height: int, position: float) -> "CountingLine":
        """A left-to-right line at `position` (0-1) of the frame height."""
        if not 0.0 < position < 1.0:
            raise ValueError("Counting line position must be between 0 and 1 (exclusive).")
        y = frame_height * position
        return cls((0.0, y), (float(frame_width), y))

    def side_of(self, point: tuple[float, float]) -> float:
        """Signed value: > 0 on the 'down' side, < 0 on the 'up' side, 0 on the line."""
        (sx, sy), (ex, ey) = self.start, self.end
        return (ex - sx) * (point[1] - sy) - (ey - sy) * (point[0] - sx)

    def contains_projection(self, point: tuple[float, float]) -> bool:
        """True if `point` projects onto the line segment (not only its extension)."""
        (sx, sy), (ex, ey) = self.start, self.end
        dx, dy = ex - sx, ey - sy
        t = ((point[0] - sx) * dx + (point[1] - sy) * dy) / (dx * dx + dy * dy)
        return 0.0 <= t <= 1.0


@dataclass(frozen=True)
class CrossingEvent:
    frame_index: int
    track_id: int
    class_name: str
    direction: str  # "down" or "up"


@dataclass
class _TrackState:
    anchor: tuple[float, float] | None  # last position that was not exactly on the line
    side: float  # side_of(anchor); 0 if the track has not left the line yet
    last_frame: int


class VehicleCounter:
    """Counts each tracked vehicle at most once when it crosses the line.

    A crossing is a sign change of the vehicle's side of the line between two
    observations, where the crossing point lies within the line segment.
    """

    def __init__(
        self,
        line: CountingLine,
        class_names: Iterable[str] = tuple(VEHICLE_CLASSES.values()),
        direction: str = "both",
        max_missing_frames: int = 150,
    ) -> None:
        names = list(class_names)
        if not names:
            raise ValueError("At least one vehicle class must be counted.")
        unknown = [name for name in names if name not in VEHICLE_CLASSES.values()]
        if unknown:
            raise ValueError(f"Unknown vehicle classes: {unknown}")
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got '{direction}'.")
        if max_missing_frames < 1:
            raise ValueError("max_missing_frames must be at least 1.")

        self.line = line
        self.direction = direction
        self._max_missing_frames = max_missing_frames
        self._counts = {name: 0 for name in names}
        self._counted_ids: set[int] = set()
        self._states: dict[int, _TrackState] = {}

    @property
    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    @property
    def total(self) -> int:
        return sum(self._counts.values())

    def update(self, tracks: Sequence[Track], frame_index: int) -> list[CrossingEvent]:
        """Process the tracks seen in one frame and return the crossings it caused."""
        events: list[CrossingEvent] = []
        for track in tracks:
            event = self._update_track(track, frame_index)
            if event is not None:
                events.append(event)
        self._forget_stale_tracks(frame_index)
        return events

    def _update_track(self, track: Track, frame_index: int) -> CrossingEvent | None:
        point = track.center
        side = self.line.side_of(point)
        state = self._states.get(track.track_id)

        if state is None:
            anchor = point if side != 0 else None
            self._states[track.track_id] = _TrackState(anchor, side, frame_index)
            return None
        if state.last_frame == frame_index:
            return None  # same track reported twice for one frame
        state.last_frame = frame_index
        if side == 0:
            return None  # exactly on the line: wait until it commits to a side

        event = None
        crossed = state.side != 0 and (side > 0) != (state.side > 0)
        if crossed and state.anchor is not None:
            event = self._register_crossing(track, state, point, side, frame_index)
        state.anchor, state.side = point, side
        return event

    def _register_crossing(
        self,
        track: Track,
        state: _TrackState,
        point: tuple[float, float],
        side: float,
        frame_index: int,
    ) -> CrossingEvent | None:
        # side_of is linear in position, so this is where the movement meets the line.
        t = state.side / (state.side - side)
        ax, ay = state.anchor
        crossing_point = (ax + t * (point[0] - ax), ay + t * (point[1] - ay))
        if not self.line.contains_projection(crossing_point):
            return None

        direction = "down" if side > 0 else "up"
        class_name = VEHICLE_CLASSES.get(track.class_id)
        if track.track_id in self._counted_ids or class_name not in self._counts:
            return None
        if self.direction != "both" and self.direction != direction:
            return None

        self._counted_ids.add(track.track_id)
        self._counts[class_name] += 1
        return CrossingEvent(frame_index, track.track_id, class_name, direction)

    def _forget_stale_tracks(self, frame_index: int) -> None:
        # Counted IDs are kept forever; only the per-track position state is dropped.
        stale = [
            track_id
            for track_id, state in self._states.items()
            if frame_index - state.last_frame > self._max_missing_frames
        ]
        for track_id in stale:
            del self._states[track_id]
