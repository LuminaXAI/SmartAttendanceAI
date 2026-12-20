from dataclasses import dataclass
from math import hypot, isfinite
import time

import numpy as np


@dataclass(frozen=True)
class TrackedPerson:
    track_id: int
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    confidence: float
    age: int


@dataclass
class _Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    confidence: float
    age: int
    missed: int
    last_seen: float


class PersonTracker:
    """
    Lightweight multi-person tracker.

    Input:
        Nx13 detections from PersonDetector.

    Association:
        Bounding-box IoU + center distance.

    This is a prototype tracker, not a biometric identity system.
    Track IDs may change after long occlusions or overlapping crossings.
    """

    def __init__(
        self,
        max_center_distance_px=120.0,
        max_missed_frames=10,
        min_iou=0.01,
    ):
        if not isfinite(max_center_distance_px) or max_center_distance_px <= 0:
            raise ValueError("max_center_distance_px must be positive.")

        if not isinstance(max_missed_frames, int) or max_missed_frames < 0:
            raise ValueError("max_missed_frames cannot be negative.")

        if not isfinite(min_iou) or not 0 <= min_iou <= 1:
            raise ValueError("min_iou must be between 0 and 1.")

        self.max_center_distance_px = float(max_center_distance_px)
        self.max_missed_frames = max_missed_frames
        self.min_iou = float(min_iou)

        self._tracks = {}
        self._next_id = 1
        self._last_update = None
        self.last_removed_ids = []

    @staticmethod
    def _iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    @staticmethod
    def _center_distance(center_a, center_b):
        return hypot(
            center_a[0] - center_b[0],
            center_a[1] - center_b[1],
        )

    @staticmethod
    def _parse_detections(detections):
        array = np.asarray(detections, dtype=np.float64)

        if array.size == 0:
            return []

        if array.ndim != 2 or array.shape[1] != 13:
            raise ValueError(
                f"Expected detections with shape (N, 13), got {array.shape}"
            )

        if not np.isfinite(array).all():
            raise ValueError("Detection contains non-finite values.")

        parsed = []

        for row in array:
            x1, y1, x2, y2 = map(float, row[:4])
            confidence = float(row[12])

            if x2 <= x1 or y2 <= y1:
                continue

            center = (
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0,
            )

            parsed.append({
                "bbox": (x1, y1, x2, y2),
                "centroid": center,
                "confidence": confidence,
            })

        return parsed

    def update(self, detections, timestamp=None):
        """
        Update tracker with detections from one frame.

        Returns only persons observed in the current frame.
        Removed track IDs are exposed through last_removed_ids.
        """

        now = time.monotonic() if timestamp is None else float(timestamp)

        if not isfinite(now):
            raise ValueError("Timestamp must be finite.")

        if self._last_update is not None and now <= self._last_update:
            raise ValueError("Timestamp must increase between updates.")

        parsed = self._parse_detections(detections)

        self._last_update = now
        self.last_removed_ids = []

        track_ids = list(self._tracks)
        pairs = []

        # Generate candidate track/detection associations.
        for track_id in track_ids:
            track = self._tracks[track_id]

            for detection_index, detection in enumerate(parsed):
                overlap = self._iou(
                    track.bbox,
                    detection["bbox"],
                )

                distance = self._center_distance(
                    track.centroid,
                    detection["centroid"],
                )

                allowed_distance = (
                    self.max_center_distance_px
                    * (1.0 + 0.25 * track.missed)
                )

                if overlap < self.min_iou and distance > allowed_distance:
                    continue

                distance_cost = min(
                    distance / allowed_distance,
                    2.0,
                )

                cost = (
                    0.65 * distance_cost
                    + 0.35 * (1.0 - overlap)
                )

                pairs.append(
                    (cost, track_id, detection_index)
                )

        # Greedy global matching: each track/detection used once.
        pairs.sort(key=lambda item: item[0])

        matched_tracks = set()
        matched_detections = set()
        assignments = {}

        for _, track_id, detection_index in pairs:
            if track_id in matched_tracks:
                continue

            if detection_index in matched_detections:
                continue

            matched_tracks.add(track_id)
            matched_detections.add(detection_index)
            assignments[detection_index] = track_id

        # Update matched tracks.
        for detection_index, track_id in assignments.items():
            detection = parsed[detection_index]
            track = self._tracks[track_id]

            track.bbox = detection["bbox"]
            track.centroid = detection["centroid"]
            track.confidence = detection["confidence"]
            track.age += 1
            track.missed = 0
            track.last_seen = now

        # Age tracks that were not detected in this frame.
        for track_id in track_ids:
            if track_id not in matched_tracks:
                self._tracks[track_id].missed += 1

        # Remove expired tracks.
        expired_ids = [
            track_id
            for track_id, track in self._tracks.items()
            if track.missed > self.max_missed_frames
        ]

        for track_id in expired_ids:
            del self._tracks[track_id]

        self.last_removed_ids = expired_ids

        # Create new tracks for unmatched detections.
        for detection_index, detection in enumerate(parsed):
            if detection_index in matched_detections:
                continue

            track_id = self._next_id
            self._next_id += 1

            self._tracks[track_id] = _Track(
                track_id=track_id,
                bbox=detection["bbox"],
                centroid=detection["centroid"],
                confidence=detection["confidence"],
                age=1,
                missed=0,
                last_seen=now,
            )

            assignments[detection_index] = track_id

        # Return visible persons in this frame.
        visible = []

        for detection_index, track_id in assignments.items():
            track = self._tracks[track_id]

            visible.append(
                TrackedPerson(
                    track_id=track.track_id,
                    bbox=track.bbox,
                    centroid=track.centroid,
                    confidence=track.confidence,
                    age=track.age,
                )
            )

        return sorted(visible, key=lambda item: item.track_id)

    def reset(self):
        self._tracks.clear()
        self._next_id = 1
        self._last_update = None
        self.last_removed_ids = []

    @property
    def active_track_count(self):
        return len(self._tracks)