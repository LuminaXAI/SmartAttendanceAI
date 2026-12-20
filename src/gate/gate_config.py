from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path
import json
import os

from src.gate.crossing_detector import (
    GateLine,
    GateCrossingDetector,
)


@dataclass(frozen=True)
class GateConfig:
    """
    Per-camera virtual gate configuration.

    Gate coordinates are normalized:
        0.0 = left/top
        1.0 = right/bottom

    Entry direction is provisional and must be calibrated
    for the real camera installation.
    """

    schema_version: int = 1

    camera_source: int | str = 0

    frame_width: int = 640
    frame_height: int = 480

    gate_start: tuple[float, float] = (0.50, 0.10)
    gate_end: tuple[float, float] = (0.50, 0.90)

    entry_direction: str = "A_TO_B"

    hysteresis_ratio: float = 0.02
    segment_margin: float = 0.05

    confirm_frames: int = 3
    max_gap_seconds: float = 3.0
    max_crossing_step_ratio: float = 0.58

    person_score_threshold: float = 0.50

    max_center_distance_ratio: float = 0.3125
    max_missed_frames: int = 12
    min_iou: float = 0.01

    def __post_init__(self):
        if self.schema_version != 1:
            raise ValueError("Unsupported gate configuration version.")

        if isinstance(self.camera_source, bool):
            raise ValueError("Invalid camera source.")

        if isinstance(self.camera_source, int):
            if self.camera_source < 0:
                raise ValueError("Camera index cannot be negative.")
        elif isinstance(self.camera_source, str):
            if not self.camera_source.strip():
                raise ValueError("Camera source cannot be empty.")
        else:
            raise ValueError("Camera source must be an index or URL.")

        for name, value in (
            ("frame_width", self.frame_width),
            ("frame_height", self.frame_height),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 2
            ):
                raise ValueError(f"Invalid {name}.")

        for name, point in (
            ("gate_start", self.gate_start),
            ("gate_end", self.gate_end),
        ):
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                raise ValueError(f"{name} must contain two coordinates.")

            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not isfinite(v)
                or not 0.0 <= v <= 1.0
                for v in point
            ):
                raise ValueError(
                    f"{name} coordinates must be between 0 and 1."
                )

            object.__setattr__(
                self,
                name,
                (float(point[0]), float(point[1])),
            )

        dx = (
            self.gate_end[0] - self.gate_start[0]
        ) * self.frame_width

        dy = (
            self.gate_end[1] - self.gate_start[1]
        ) * self.frame_height

        if hypot(dx, dy) <= 0:
            raise ValueError("Gate line cannot have zero length.")

        if self.entry_direction not in ("A_TO_B", "B_TO_A"):
            raise ValueError("entry_direction must be A_TO_B or B_TO_A.")

        self._validate_positive(
            "hysteresis_ratio",
            self.hysteresis_ratio,
        )

        if self.hysteresis_ratio > 0.25:
            raise ValueError("Hysteresis ratio is too large.")

        if (
            not isfinite(self.segment_margin)
            or not 0 <= self.segment_margin <= 0.5
        ):
            raise ValueError("Invalid segment_margin.")

        if (
            isinstance(self.confirm_frames, bool)
            or not isinstance(self.confirm_frames, int)
            or self.confirm_frames < 2
        ):
            raise ValueError("confirm_frames must be at least 2.")

        self._validate_positive(
            "max_gap_seconds",
            self.max_gap_seconds,
        )

        self._validate_positive(
            "max_crossing_step_ratio",
            self.max_crossing_step_ratio,
        )

        if not 0 < self.person_score_threshold <= 1:
            raise ValueError("person_score_threshold must be in (0, 1].")

        self._validate_positive(
            "max_center_distance_ratio",
            self.max_center_distance_ratio,
        )

        if (
            isinstance(self.max_missed_frames, bool)
            or not isinstance(self.max_missed_frames, int)
            or self.max_missed_frames < 0
        ):
            raise ValueError("Invalid max_missed_frames.")

        if not 0 <= self.min_iou <= 1:
            raise ValueError("min_iou must be between 0 and 1.")

    @staticmethod
    def _validate_positive(name, value):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be positive and finite.")

    def to_gate_line(self, width=None, height=None):
        """Convert normalized gate coordinates into pixel coordinates."""

        width = self.frame_width if width is None else int(width)
        height = self.frame_height if height is None else int(height)

        if width < 2 or height < 2:
            raise ValueError("Invalid image dimensions.")

        start = (
            self.gate_start[0] * width,
            self.gate_start[1] * height,
        )

        end = (
            self.gate_end[0] * width,
            self.gate_end[1] * height,
        )

        hysteresis = self.hysteresis_ratio * min(width, height)

        return GateLine(
            start=start,
            end=end,
            hysteresis_px=hysteresis,
            segment_margin=self.segment_margin,
        )

    def build_crossing_detector(self, width=None, height=None):
        width = self.frame_width if width is None else int(width)
        height = self.frame_height if height is None else int(height)

        return GateCrossingDetector(
            gate=self.to_gate_line(width, height),
            confirm_frames=self.confirm_frames,
            max_gap_seconds=self.max_gap_seconds,
            max_crossing_step_px=(
                self.max_crossing_step_ratio * min(width, height)
            ),
        )

    def build_person_tracker(self):
        from src.gate.person_tracker import PersonTracker

        return PersonTracker(
            max_center_distance_px=(
                self.max_center_distance_ratio
                * min(self.frame_width, self.frame_height)
            ),
            max_missed_frames=self.max_missed_frames,
            min_iou=self.min_iou,
        )

    def attendance_direction(self, crossing_direction):
        """
        Translate geometric movement into business meaning.

        The entry direction is installation-specific.
        """

        if crossing_direction not in ("A_TO_B", "B_TO_A"):
            raise ValueError("Invalid crossing direction.")

        return (
            "ENTRY"
            if crossing_direction == self.entry_direction
            else "EXIT"
        )

    def to_dict(self):
        data = {
            "schema_version": self.schema_version,
            "camera_source": self.camera_source,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "gate_start": list(self.gate_start),
            "gate_end": list(self.gate_end),
            "entry_direction": self.entry_direction,
            "hysteresis_ratio": self.hysteresis_ratio,
            "segment_margin": self.segment_margin,
            "confirm_frames": self.confirm_frames,
            "max_gap_seconds": self.max_gap_seconds,
            "max_crossing_step_ratio": self.max_crossing_step_ratio,
            "person_score_threshold": self.person_score_threshold,
            "max_center_distance_ratio": self.max_center_distance_ratio,
            "max_missed_frames": self.max_missed_frames,
            "min_iou": self.min_iou,
        }

        return data

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Configuration root must be a JSON object.")

        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed

        if unknown:
            raise ValueError(
                f"Unknown configuration fields: {sorted(unknown)}"
            )

        return cls(**data)

    @classmethod
    def load(cls, path):
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        return cls.from_dict(data)

    def save(self, path):
        """
        Atomic save to prevent partially-written JSON configuration.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_name(path.name + ".tmp")

        try:
            with temporary.open("w", encoding="utf-8") as file:
                json.dump(
                    self.to_dict(),
                    file,
                    ensure_ascii=False,
                    indent=4,
                )
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())

            temporary.replace(path)

        finally:
            if temporary.exists():
                temporary.unlink()