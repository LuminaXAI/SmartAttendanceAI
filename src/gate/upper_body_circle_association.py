from dataclasses import dataclass
import math

import numpy as np


class CircleAssociationError(ValueError):
    pass


@dataclass(frozen=True)
class UpperBodyCircle:
    track_id: object
    center: tuple[float, float]
    radius: float


@dataclass(frozen=True)
class CircleFaceMatch:
    track_id: object
    face_index: int
    face_bbox: tuple[float, float, float, float]
    face_confidence: float
    distance_ratio: float
    face_height_ratio: float


@dataclass(frozen=True)
class CircleAssociationBatch:
    matches: tuple[CircleFaceMatch, ...]
    ambiguous_face_indices: tuple[int, ...]
    ambiguous_track_ids: tuple
    unmatched_face_indices: tuple[int, ...]
    unmatched_track_ids: tuple


def make_upper_body_circle(
    track_id,
    detection,
    frame_width,
    frame_height,
    *,
    min_radius_px=20.0,
    max_radius_diagonal_ratio=0.90,
):
    """
    Build an experimental upper-body circle from MediaPipe landmarks.

    Landmark order:
        0: hip center
        1: full-body point
        2: shoulder center
        3: upper-body point

    The upper-body circle uses landmark 2 as its center
    and the distance between landmarks 2 and 3 as its radius.

    This geometry is experimental and does not establish identity.
    """

    try:
        hash(track_id)
    except TypeError as exc:
        raise CircleAssociationError(
            "Track ID must be hashable."
        ) from exc

    for name, value in (
        ("frame_width", frame_width),
        ("frame_height", frame_height),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 2
        ):
            raise CircleAssociationError(
                f"{name} must be an integer >= 2."
            )

    values = np.asarray(detection, dtype=np.float64)

    if values.shape != (13,):
        return None

    if not np.isfinite(values).all():
        return None

    x1, y1, x2, y2 = values[:4]

    if x2 <= x1 or y2 <= y1:
        return None

    score = float(values[12])

    if not 0.0 <= score <= 1.0:
        return None

    if (
        not math.isfinite(min_radius_px)
        or min_radius_px <= 0
        or not math.isfinite(max_radius_diagonal_ratio)
        or not 0 < max_radius_diagonal_ratio <= 1
    ):
        raise CircleAssociationError(
            "Invalid circle radius limits."
        )

    points = values[4:12].reshape(4, 2)

    shoulder = points[2]
    upper_body = points[3]

    radius = float(
        np.linalg.norm(shoulder - upper_body)
    )

    max_radius = (
        max_radius_diagonal_ratio
        * math.hypot(frame_width, frame_height)
    )

    if (
        not math.isfinite(radius)
        or radius < min_radius_px
        or radius > max_radius
    ):
        return None

    center = (
        float(shoulder[0]),
        float(shoulder[1]),
    )

    return UpperBodyCircle(
        track_id=track_id,
        center=center,
        radius=radius,
    )


class UpperBodyCircleAssociator:
    """
    Experimental one-to-one association between YuNet faces
    and tracked persons using MediaPipe upper-body circles.

    This component does not identify employees, perform liveness
    checks, or record attendance.
    """

    def __init__(
        self,
        *,
        min_face_confidence=0.85,
        max_center_distance_ratio=0.45,
        min_face_height_ratio=0.18,
        max_face_height_ratio=0.85,
    ):
        values = {
            "min_face_confidence": min_face_confidence,
            "max_center_distance_ratio": max_center_distance_ratio,
            "min_face_height_ratio": min_face_height_ratio,
            "max_face_height_ratio": max_face_height_ratio,
        }

        for name, value in values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise CircleAssociationError(
                    f"Invalid {name}."
                )

        if not 0 < min_face_confidence <= 1:
            raise CircleAssociationError(
                "Invalid face confidence threshold."
            )

        if max_center_distance_ratio <= 0:
            raise CircleAssociationError(
                "max_center_distance_ratio must be positive."
            )

        if not (
            0 < min_face_height_ratio
            < max_face_height_ratio
        ):
            raise CircleAssociationError(
                "Invalid face height ratio limits."
            )

        self.min_face_confidence = float(
            min_face_confidence
        )
        self.max_center_distance_ratio = float(
            max_center_distance_ratio
        )
        self.min_face_height_ratio = float(
            min_face_height_ratio
        )
        self.max_face_height_ratio = float(
            max_face_height_ratio
        )

    @staticmethod
    def _parse_people(people):
        parsed = []
        seen = set()

        for person in people:
            if not hasattr(person, "track_id"):
                raise CircleAssociationError(
                    "Person must expose track_id."
                )

            track_id = person.track_id

            try:
                hash(track_id)
            except TypeError as exc:
                raise CircleAssociationError(
                    "Track ID must be hashable."
                ) from exc

            if track_id in seen:
                raise CircleAssociationError(
                    f"Duplicate Track ID: {track_id}"
                )

            seen.add(track_id)
            parsed.append(track_id)

        return parsed

    @staticmethod
    def _parse_circles(track_ids, circles_by_track):
        if not isinstance(circles_by_track, dict):
            raise CircleAssociationError(
                "circles_by_track must be a dictionary."
            )

        track_set = set(track_ids)
        parsed = {}

        for track_id, circle in circles_by_track.items():
            if track_id not in track_set:
                raise CircleAssociationError(
                    f"Circle references unknown Track ID: {track_id}"
                )

            if not isinstance(circle, UpperBodyCircle):
                raise CircleAssociationError(
                    "Circle must be an UpperBodyCircle."
                )

            if circle.track_id != track_id:
                raise CircleAssociationError(
                    "Circle Track ID does not match its dictionary key."
                )

            center = np.asarray(
                circle.center,
                dtype=np.float64,
            )

            if center.shape != (2,) or not np.isfinite(center).all():
                raise CircleAssociationError(
                    "Circle center must contain two finite coordinates."
                )

            if (
                isinstance(circle.radius, bool)
                or not isinstance(circle.radius, (int, float))
                or not math.isfinite(circle.radius)
                or circle.radius <= 0
            ):
                raise CircleAssociationError(
                    "Circle radius must be positive and finite."
                )

            parsed[track_id] = circle

        return parsed

    @staticmethod
    def _parse_faces(faces):
        if faces is None:
            return []

        try:
            array = np.asarray(faces, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CircleAssociationError(
                "Invalid YuNet face detections."
            ) from exc

        if array.size == 0:
            return []

        if array.ndim != 2 or array.shape[1] != 15:
            raise CircleAssociationError(
                f"Expected YuNet output Nx15, got {array.shape}."
            )

        if not np.isfinite(array).all():
            raise CircleAssociationError(
                "Face detections contain non-finite values."
            )

        parsed = []

        for index, row in enumerate(array):
            x, y, width, height = map(float, row[:4])
            confidence = float(row[14])

            if width <= 0 or height <= 0:
                raise CircleAssociationError(
                    f"Invalid face dimensions at index {index}."
                )

            if not 0 <= confidence <= 1:
                raise CircleAssociationError(
                    f"Invalid face confidence at index {index}."
                )

            parsed.append({
                "index": index,
                "bbox": (
                    x,
                    y,
                    x + width,
                    y + height,
                ),
                "center": (
                    x + width / 2.0,
                    y + height / 2.0,
                ),
                "height": height,
                "confidence": confidence,
            })

        return parsed

    def _evaluate(self, face, circle):
        cx, cy = circle.center
        fx, fy = face["center"]

        distance = math.hypot(
            fx - cx,
            fy - cy,
        )

        distance_ratio = distance / circle.radius

        face_height_ratio = (
            face["height"] / circle.radius
        )

        accepted = (
            face["confidence"] >= self.min_face_confidence
            and distance_ratio <= self.max_center_distance_ratio
            and self.min_face_height_ratio
            <= face_height_ratio
            <= self.max_face_height_ratio
        )

        return {
            "distance_ratio": distance_ratio,
            "face_height_ratio": face_height_ratio,
            "accepted": accepted,
        }

    def associate(
        self,
        people,
        circles_by_track,
        faces,
    ):
        """
        Associate faces to tracked persons.

        A relationship is accepted only when it is unique in both
        directions: one face for one track and one track for one face.
        """

        track_ids = self._parse_people(people)

        circles = self._parse_circles(
            track_ids,
            circles_by_track,
        )

        faces = self._parse_faces(faces)

        face_candidates = {
            face["index"]: []
            for face in faces
        }

        track_candidates = {
            track_id: []
            for track_id in track_ids
        }

        measurements = {}

        for face in faces:
            if face["confidence"] < self.min_face_confidence:
                continue

            for track_id, circle in circles.items():
                result = self._evaluate(face, circle)

                measurements[
                    (face["index"], track_id)
                ] = result

                if result["accepted"]:
                    face_candidates[
                        face["index"]
                    ].append(track_id)

                    track_candidates[
                        track_id
                    ].append(face["index"])

        ambiguous_faces = set()
        ambiguous_tracks = set()

        for face_index, candidates in face_candidates.items():
            if len(candidates) > 1:
                ambiguous_faces.add(face_index)
                ambiguous_tracks.update(candidates)

        for track_id, face_indices in track_candidates.items():
            if len(face_indices) > 1:
                ambiguous_tracks.add(track_id)
                ambiguous_faces.update(face_indices)

        matches = []
        matched_faces = set()
        matched_tracks = set()

        for face in faces:
            face_index = face["index"]

            if face_index in ambiguous_faces:
                continue

            candidates = face_candidates[face_index]

            if len(candidates) != 1:
                continue

            track_id = candidates[0]

            if track_id in ambiguous_tracks:
                continue

            if len(track_candidates[track_id]) != 1:
                continue

            result = measurements[
                (face_index, track_id)
            ]

            matches.append(
                CircleFaceMatch(
                    track_id=track_id,
                    face_index=face_index,
                    face_bbox=face["bbox"],
                    face_confidence=face["confidence"],
                    distance_ratio=result["distance_ratio"],
                    face_height_ratio=result["face_height_ratio"],
                )
            )

            matched_faces.add(face_index)
            matched_tracks.add(track_id)

        all_faces = {
            face["index"]
            for face in faces
        }

        all_tracks = set(track_ids)

        return CircleAssociationBatch(
            matches=tuple(matches),
            ambiguous_face_indices=tuple(
                sorted(ambiguous_faces)
            ),
            ambiguous_track_ids=tuple(
                sorted(ambiguous_tracks, key=str)
            ),
            unmatched_face_indices=tuple(
                sorted(
                    all_faces
                    - matched_faces
                    - ambiguous_faces
                )
            ),
            unmatched_track_ids=tuple(
                sorted(
                    all_tracks
                    - matched_tracks
                    - ambiguous_tracks,
                    key=str,
                )
            ),
        )
