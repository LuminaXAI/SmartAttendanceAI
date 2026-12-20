from dataclasses import dataclass
from math import hypot, isfinite
import time
from typing import Hashable


Point = tuple[float, float]


@dataclass(frozen=True)
class GateLine:
    """
    A directed virtual gate line.

    Positive/negative sides are determined by endpoint order:
    start -> end.

    Direction:
        negative side -> positive side = A_TO_B
        positive side -> negative side = B_TO_A
    """

    start: Point
    end: Point
    hysteresis_px: float = 8.0
    segment_margin: float = 0.05

    def __post_init__(self):
        if len(self.start) != 2 or len(self.end) != 2:
            raise ValueError("Gate endpoints must be 2D points.")

        start = tuple(float(v) for v in self.start)
        end = tuple(float(v) for v in self.end)

        if not all(isfinite(v) for v in start + end):
            raise ValueError("Gate coordinates must be finite.")

        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

        dx = end[0] - start[0]
        dy = end[1] - start[1]

        if hypot(dx, dy) <= 0:
            raise ValueError("Gate line cannot have zero length.")

        if not isfinite(self.hysteresis_px) or self.hysteresis_px <= 0:
            raise ValueError("Hysteresis must be positive.")

        if (
            not isfinite(self.segment_margin)
            or self.segment_margin < 0
            or self.segment_margin > 0.5
        ):
            raise ValueError("Invalid segment margin.")

    @property
    def length(self):
        return hypot(
            self.end[0] - self.start[0],
            self.end[1] - self.start[1],
        )

    def signed_distance(self, point: Point) -> float:
        """Signed perpendicular distance from point to infinite line."""

        x, y = point
        x1, y1 = self.start
        x2, y2 = self.end

        dx = x2 - x1
        dy = y2 - y1

        return (
            dx * (y - y1) - dy * (x - x1)
        ) / self.length

    def classify(self, point: Point) -> int:
        """
        Returns:
            -1: side A
             0: hysteresis/dead zone
            +1: side B
        """

        distance = self.signed_distance(point)

        if distance > self.hysteresis_px:
            return 1

        if distance < -self.hysteresis_px:
            return -1

        return 0

    def segment_intersection(
        self,
        point_a: Point,
        point_b: Point,
    ) -> Point | None:
        """
        Intersects a movement segment with the finite gate segment.

        Returns None when the path did not cross the actual gate segment.
        """

        d1 = self.signed_distance(point_a)
        d2 = self.signed_distance(point_b)

        denominator = d1 - d2

        if abs(denominator) < 1e-9:
            return None

        t = d1 / denominator

        if t < 0.0 or t > 1.0:
            return None

        ix = point_a[0] + t * (point_b[0] - point_a[0])
        iy = point_a[1] + t * (point_b[1] - point_a[1])

        x1, y1 = self.start
        x2, y2 = self.end

        dx = x2 - x1
        dy = y2 - y1

        length_squared = dx * dx + dy * dy

        u = (
            (ix - x1) * dx + (iy - y1) * dy
        ) / length_squared

        if (
            u < -self.segment_margin
            or u > 1.0 + self.segment_margin
        ):
            return None

        return (float(ix), float(iy))


@dataclass(frozen=True)
class GateCrossing:
    track_id: Hashable
    direction: str
    crossing_point: Point
    timestamp: float
    confirmed_at: float
    from_side: int
    to_side: int


@dataclass
class _TrackState:
    last_seen: float
    stable_side: int | None = None
    stable_point: Point | None = None

    candidate_side: int | None = None
    candidate_frames: int = 0

    candidate_intersection: Point | None = None
    candidate_timestamp: float | None = None


class GateCrossingDetector:
    """
    Converts tracked person-centroid positions into confirmed gate crossings.

    This module:
    - Does not detect people.
    - Does not assign employee identities.
    - Does not write attendance events.
    """

    def __init__(
        self,
        gate: GateLine,
        confirm_frames: int = 3,
        max_gap_seconds: float = 2.0,
        max_crossing_step_px: float = 300.0,
    ):
        if not isinstance(gate, GateLine):
            raise TypeError("gate must be a GateLine.")

        if not isinstance(confirm_frames, int) or confirm_frames < 2:
            raise ValueError("confirm_frames must be at least 2.")

        if (
            not isfinite(max_gap_seconds)
            or max_gap_seconds <= 0
        ):
            raise ValueError("max_gap_seconds must be positive.")

        if (
            not isfinite(max_crossing_step_px)
            or max_crossing_step_px <= 0
        ):
            raise ValueError("max_crossing_step_px must be positive.")

        self.gate = gate
        self.confirm_frames = confirm_frames
        self.max_gap_seconds = float(max_gap_seconds)
        self.max_crossing_step_px = float(max_crossing_step_px)

        self._tracks: dict[Hashable, _TrackState] = {}

    @staticmethod
    def _validate_point(point) -> Point:
        if len(point) != 2:
            raise ValueError("Centroid must contain x and y.")

        x, y = float(point[0]), float(point[1])

        if not isfinite(x) or not isfinite(y):
            raise ValueError("Centroid coordinates must be finite.")

        return (x, y)

    def _clear_candidate(self, state):
        state.candidate_side = None
        state.candidate_frames = 0
        state.candidate_intersection = None
        state.candidate_timestamp = None

    def update(
        self,
        track_id: Hashable,
        centroid: Point,
        timestamp: float | None = None,
    ) -> GateCrossing | None:
        """
        Feed one tracked person's centroid for one video frame.

        Returns a GateCrossing only after the opposite side is confirmed.
        """

        try:
            hash(track_id)
        except TypeError as exc:
            raise ValueError("track_id must be hashable.") from exc

        point = self._validate_point(centroid)

        now = time.monotonic() if timestamp is None else float(timestamp)

        if not isfinite(now):
            raise ValueError("Timestamp must be finite.")

        state = self._tracks.get(track_id)

        if state is not None:
            if now <= state.last_seen:
                raise ValueError(
                    "Timestamp must increase for each track update."
                )

            if now - state.last_seen > self.max_gap_seconds:
                state = None

        if state is None:
            state = _TrackState(last_seen=now)
            self._tracks[track_id] = state
        else:
            state.last_seen = now

        side = self.gate.classify(point)

        # The first stable observation establishes the starting side.
        if state.stable_side is None:
            if side != 0:
                state.stable_side = side
                state.stable_point = point

            return None

        # No decision while the person is inside the dead zone.
        if side == 0:
            return None

        # Person remains on the original side or returns before confirmation.
        if side == state.stable_side:
            state.stable_point = point
            self._clear_candidate(state)
            return None

        # First observation on the opposite side.
        if state.candidate_side is None:
            anchor = state.stable_point

            if anchor is None:
                state.stable_side = side
                state.stable_point = point
                return None

            movement = hypot(
                point[0] - anchor[0],
                point[1] - anchor[1],
            )

            if movement > self.max_crossing_step_px:
                # A tracking jump is not accepted as a crossing.
                state.stable_side = side
                state.stable_point = point
                return None

            intersection = self.gate.segment_intersection(
                anchor,
                point,
            )

            if intersection is None:
                # The person changed sides outside the finite gate segment.
                state.stable_side = side
                state.stable_point = point
                return None

            state.candidate_side = side
            state.candidate_frames = 1
            state.candidate_intersection = intersection
            state.candidate_timestamp = now

            return None

        # Additional observations confirm the crossing.
        state.candidate_frames += 1

        if state.candidate_frames < self.confirm_frames:
            return None

        original_side = state.stable_side
        destination_side = state.candidate_side

        direction = (
            "A_TO_B"
            if original_side == -1 and destination_side == 1
            else "B_TO_A"
        )

        event = GateCrossing(
            track_id=track_id,
            direction=direction,
            crossing_point=state.candidate_intersection,
            timestamp=state.candidate_timestamp,
            confirmed_at=now,
            from_side=original_side,
            to_side=destination_side,
        )

        state.stable_side = destination_side
        state.stable_point = point
        self._clear_candidate(state)

        return event

    def forget(self, track_id: Hashable) -> bool:
        """Remove a finished/lost tracker."""

        return self._tracks.pop(track_id, None) is not None

    def prune(self, timestamp: float | None = None) -> int:
        """Remove tracks not updated within max_gap_seconds."""

        now = time.monotonic() if timestamp is None else float(timestamp)

        if not isfinite(now):
            raise ValueError("Timestamp must be finite.")

        stale_ids = [
            track_id
            for track_id, state in self._tracks.items()
            if now - state.last_seen > self.max_gap_seconds
        ]

        for track_id in stale_ids:
            del self._tracks[track_id]

        return len(stale_ids)

    @property
    def active_track_count(self):
        return len(self._tracks)