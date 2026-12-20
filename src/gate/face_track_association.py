from dataclasses import dataclass
from math import isfinite
from typing import Hashable

import numpy as np


class FaceAssociationError(ValueError):
    pass


@dataclass(frozen=True)
class FaceTrackMatch:
    track_id: Hashable
    face_index: int
    face_bbox: tuple[float, float, float, float]
    person_bbox: tuple[float, float, float, float]
    face_confidence: float
    association_score: float


@dataclass(frozen=True)
class AssociationBatch:
    matches: tuple[FaceTrackMatch, ...]
    ambiguous_face_indices: tuple[int, ...]
    ambiguous_track_ids: tuple[Hashable, ...]
    unmatched_face_indices: tuple[int, ...]
    unmatched_track_ids: tuple[Hashable, ...]


@dataclass(frozen=True)
class _Person:
    track_id: Hashable
    bbox: tuple[float, float, float, float]


class FaceTrackAssociation:
    """
    Associate YuNet face detections with tracked full-body detections.

    YuNet input:
        Nx15:
        x, y, width, height, 10 landmarks, confidence.

    Person input:
        Objects exposing track_id and bbox (XYXY).

    Policy:
        - Face must be substantially inside the person box.
        - Face center must be in the upper body region.
        - One face can belong to only one person.
        - One person can receive only one face.
        - Ambiguous associations are rejected, never guessed.

    This component does not recognize employee identity.
    """

    def __init__(
        self,
        *,
        min_face_confidence=0.85,
        min_face_coverage=0.85,
        min_horizontal_ratio=0.10,
        max_horizontal_ratio=0.90,
        min_vertical_ratio=0.02,
        max_vertical_ratio=0.45,
    ):
        values = {
            "min_face_confidence": min_face_confidence,
            "min_face_coverage": min_face_coverage,
            "min_horizontal_ratio": min_horizontal_ratio,
            "max_horizontal_ratio": max_horizontal_ratio,
            "min_vertical_ratio": min_vertical_ratio,
            "max_vertical_ratio": max_vertical_ratio,
        }

        for name, value in values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"Invalid {name}.")

        if not 0 < min_face_confidence <= 1:
            raise ValueError("Invalid face confidence threshold.")

        if not 0 < min_face_coverage <= 1:
            raise ValueError("Invalid face coverage threshold.")

        if not (
            0 <= min_horizontal_ratio
            < max_horizontal_ratio <= 1
        ):
            raise ValueError("Invalid horizontal association limits.")

        if not (
            0 <= min_vertical_ratio
            < max_vertical_ratio <= 1
        ):
            raise ValueError("Invalid vertical association limits.")

        self.min_face_confidence = float(min_face_confidence)
        self.min_face_coverage = float(min_face_coverage)

        self.min_horizontal_ratio = float(min_horizontal_ratio)
        self.max_horizontal_ratio = float(max_horizontal_ratio)

        self.min_vertical_ratio = float(min_vertical_ratio)
        self.max_vertical_ratio = float(max_vertical_ratio)

    @staticmethod
    def _parse_people(people):
        parsed = []
        seen_ids = set()

        for person in people:
            if not hasattr(person, "track_id") or not hasattr(person, "bbox"):
                raise FaceAssociationError(
                    "Person must expose track_id and bbox."
                )

            track_id = person.track_id

            try:
                hash(track_id)
            except TypeError as exc:
                raise FaceAssociationError(
                    "Track ID must be hashable."
                ) from exc

            if track_id in seen_ids:
                raise FaceAssociationError(
                    f"Duplicate Track ID: {track_id}"
                )

            seen_ids.add(track_id)

            try:
                values = np.asarray(person.bbox, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise FaceAssociationError(
                    "Invalid person bounding box."
                ) from exc

            if values.shape != (4,) or not np.isfinite(values).all():
                raise FaceAssociationError(
                    "Person box must contain four finite coordinates."
                )

            x1, y1, x2, y2 = map(float, values)

            if x2 <= x1 or y2 <= y1:
                raise FaceAssociationError(
                    "Person box dimensions must be positive."
                )

            parsed.append(
                _Person(
                    track_id=track_id,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return parsed

    @staticmethod
    def _parse_faces(faces):
        if faces is None:
            return []

        try:
            array = np.asarray(faces, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise FaceAssociationError(
                "Invalid YuNet face detections."
            ) from exc

        if array.size == 0:
            return []

        if array.ndim != 2 or array.shape[1] != 15:
            raise FaceAssociationError(
                f"Expected YuNet output Nx15, got {array.shape}."
            )

        if not np.isfinite(array).all():
            raise FaceAssociationError(
                "Face detections contain non-finite values."
            )

        parsed = []

        for index, row in enumerate(array):
            x, y, width, height = map(float, row[:4])
            confidence = float(row[14])

            if width <= 0 or height <= 0:
                raise FaceAssociationError(
                    f"Invalid face box at index {index}."
                )

            if not 0 <= confidence <= 1:
                raise FaceAssociationError(
                    f"Invalid face confidence at index {index}."
                )

            parsed.append({
                "index": index,
                "bbox": (x, y, x + width, y + height),
                "confidence": confidence,
            })

        return parsed

    @staticmethod
    def _face_coverage(face_bbox, person_bbox):
        fx1, fy1, fx2, fy2 = face_bbox
        px1, py1, px2, py2 = person_bbox

        ix1 = max(fx1, px1)
        iy1 = max(fy1, py1)
        ix2 = min(fx2, px2)
        iy2 = min(fy2, py2)

        intersection = (
            max(0.0, ix2 - ix1)
            * max(0.0, iy2 - iy1)
        )

        face_area = (fx2 - fx1) * (fy2 - fy1)

        if face_area <= 0:
            return 0.0

        return intersection / face_area

    def _candidate_score(self, face_bbox, person_bbox):
        px1, py1, px2, py2 = person_bbox
        fx1, fy1, fx2, fy2 = face_bbox

        person_width = px2 - px1
        person_height = py2 - py1

        if person_width <= 0 or person_height <= 0:
            return None

        center_x = (fx1 + fx2) / 2
        center_y = (fy1 + fy2) / 2

        horizontal_ratio = (
            center_x - px1
        ) / person_width

        vertical_ratio = (
            center_y - py1
        ) / person_height

        if not (
            self.min_horizontal_ratio
            <= horizontal_ratio
            <= self.max_horizontal_ratio
        ):
            return None

        if not (
            self.min_vertical_ratio
            <= vertical_ratio
            <= self.max_vertical_ratio
        ):
            return None

        coverage = self._face_coverage(
            face_bbox,
            person_bbox,
        )

        if coverage < self.min_face_coverage:
            return None

        horizontal_error = min(
            abs(horizontal_ratio - 0.5) / 0.4,
            1.0,
        )

        vertical_error = min(
            abs(vertical_ratio - 0.23) / 0.23,
            1.0,
        )

        cost = (
            0.45 * horizontal_error
            + 0.35 * vertical_error
            + 0.20 * (1.0 - coverage)
        )

        return max(0.0, min(1.0, 1.0 - cost))

    def associate(self, people, faces):
        """
        Return unique, geometrically valid face-to-track associations.

        Input face indices refer to the original YuNet result array.
        """

        people = self._parse_people(people)
        faces = self._parse_faces(faces)

        face_candidates = {
            face["index"]: []
            for face in faces
        }

        person_candidates = {
            person.track_id: []
            for person in people
        }

        # Build the candidate association graph.
        for face in faces:
            if face["confidence"] < self.min_face_confidence:
                continue

            for person in people:
                score = self._candidate_score(
                    face["bbox"],
                    person.bbox,
                )

                if score is None:
                    continue

                face_index = face["index"]

                face_candidates[face_index].append(
                    (person.track_id, score)
                )

                person_candidates[person.track_id].append(
                    face_index
                )

        ambiguous_faces = set()
        ambiguous_tracks = set()

        # A face inside multiple body boxes is ambiguous.
        for face_index, candidates in face_candidates.items():
            if len(candidates) > 1:
                ambiguous_faces.add(face_index)

                for track_id, _ in candidates:
                    ambiguous_tracks.add(track_id)

        # Multiple faces inside one person's candidate region are
        # also ambiguous. Do not arbitrarily select one.
        for track_id, face_indices in person_candidates.items():
            if len(face_indices) > 1:
                ambiguous_tracks.add(track_id)
                ambiguous_faces.update(face_indices)

        persons_by_id = {
            person.track_id: person
            for person in people
        }

        matches = []
        matched_faces = set()
        matched_tracks = set()

        # Only isolated one-to-one candidate relationships are accepted.
        for face_index, candidates in face_candidates.items():
            if face_index in ambiguous_faces:
                continue

            if len(candidates) != 1:
                continue

            track_id, score = candidates[0]

            if track_id in ambiguous_tracks:
                continue

            if len(person_candidates[track_id]) != 1:
                continue

            face = faces[face_index]
            person = persons_by_id[track_id]

            matches.append(
                FaceTrackMatch(
                    track_id=track_id,
                    face_index=face_index,
                    face_bbox=face["bbox"],
                    person_bbox=person.bbox,
                    face_confidence=face["confidence"],
                    association_score=score,
                )
            )

            matched_faces.add(face_index)
            matched_tracks.add(track_id)

        all_face_indices = {
            face["index"] for face in faces
        }

        all_track_ids = {
            person.track_id for person in people
        }

        return AssociationBatch(
            matches=tuple(matches),
            ambiguous_face_indices=tuple(
                sorted(ambiguous_faces)
            ),
            ambiguous_track_ids=tuple(
                sorted(ambiguous_tracks, key=str)
            ),
            unmatched_face_indices=tuple(
                sorted(
                    all_face_indices
                    - matched_faces
                    - ambiguous_faces
                )
            ),
            unmatched_track_ids=tuple(
                sorted(
                    all_track_ids
                    - matched_tracks
                    - ambiguous_tracks,
                    key=str,
                )
            ),
        )