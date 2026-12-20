from dataclasses import dataclass

import numpy as np
import pytest

from src.gate.face_track_association import (
    FaceTrackAssociation,
    FaceAssociationError,
)


@dataclass
class FakePerson:
    track_id: int
    bbox: tuple


def person(track_id, bbox):
    return FakePerson(track_id, bbox)


def face(x, y, width=50, height=55, confidence=0.99):
    return np.array(
        [x, y, width, height]
        + [0.0] * 10
        + [confidence],
        dtype=np.float64,
    )


def face_array(*rows):
    if not rows:
        return np.empty((0, 15), dtype=np.float64)

    return np.stack(rows)


def test_face_is_associated_with_correct_track():
    engine = FaceTrackAssociation()

    people = [
        person(1, (100, 50, 300, 450)),
        person(2, (350, 50, 550, 450)),
    ]

    faces = face_array(
        face(170, 70),
        face(420, 70),
    )

    result = engine.associate(people, faces)

    assert len(result.matches) == 2
    assert result.matches[0].track_id == 1
    assert result.matches[0].face_index == 0
    assert result.matches[1].track_id == 2
    assert result.matches[1].face_index == 1


def test_face_outside_person_box_is_not_associated():
    engine = FaceTrackAssociation()

    result = engine.associate(
        [person(1, (100, 100, 300, 450))],
        face_array(face(170, 20)),
    )

    assert result.matches == ()
    assert result.unmatched_face_indices == (0,)
    assert result.unmatched_track_ids == (1,)


def test_face_in_lower_body_region_is_not_associated():
    engine = FaceTrackAssociation()

    result = engine.associate(
        [person(1, (100, 50, 300, 450))],
        face_array(face(170, 300)),
    )

    assert result.matches == ()
    assert result.unmatched_face_indices == (0,)


def test_low_confidence_face_is_not_associated():
    engine = FaceTrackAssociation()

    result = engine.associate(
        [person(1, (100, 50, 300, 450))],
        face_array(face(170, 70, confidence=0.60)),
    )

    assert result.matches == ()
    assert result.unmatched_face_indices == (0,)


def test_overlapping_person_boxes_make_face_ambiguous():
    engine = FaceTrackAssociation()

    people = [
        person(1, (100, 50, 300, 450)),
        person(2, (150, 50, 350, 450)),
    ]

    result = engine.associate(
        people,
        face_array(face(180, 70)),
    )

    assert result.matches == ()
    assert result.ambiguous_face_indices == (0,)
    assert set(result.ambiguous_track_ids) == {1, 2}


def test_multiple_faces_for_one_person_are_ambiguous():
    engine = FaceTrackAssociation()

    people = [
        person(1, (100, 50, 300, 450)),
    ]

    result = engine.associate(
        people,
        face_array(
            face(150, 70),
            face(205, 70),
        ),
    )

    assert result.matches == ()
    assert result.ambiguous_face_indices == (0, 1)
    assert result.ambiguous_track_ids == (1,)


def test_no_faces_returns_all_tracks_unmatched():
    engine = FaceTrackAssociation()

    result = engine.associate(
        [person(1, (100, 50, 300, 450))],
        None,
    )

    assert result.matches == ()
    assert result.unmatched_track_ids == (1,)


def test_no_people_returns_faces_unmatched():
    engine = FaceTrackAssociation()

    result = engine.associate(
        [],
        face_array(face(170, 70)),
    )

    assert result.matches == ()
    assert result.unmatched_face_indices == (0,)


def test_duplicate_track_ids_are_rejected():
    engine = FaceTrackAssociation()

    with pytest.raises(FaceAssociationError):
        engine.associate(
            [
                person(1, (100, 50, 300, 450)),
                person(1, (350, 50, 550, 450)),
            ],
            face_array(),
        )


def test_invalid_yunet_shape_is_rejected():
    engine = FaceTrackAssociation()

    with pytest.raises(FaceAssociationError):
        engine.associate(
            [person(1, (100, 50, 300, 450))],
            np.zeros((1, 5)),
        )


def test_nonfinite_face_coordinates_are_rejected():
    engine = FaceTrackAssociation()

    invalid = face_array(face(170, 70))
    invalid[0, 0] = np.nan

    with pytest.raises(FaceAssociationError):
        engine.associate(
            [person(1, (100, 50, 300, 450))],
            invalid,
        )


def test_invalid_person_box_is_rejected():
    engine = FaceTrackAssociation()

    with pytest.raises(FaceAssociationError):
        engine.associate(
            [person(1, (100, 100, 50, 450))],
            face_array(),
        )


def test_ambiguous_face_is_never_assigned_to_either_person():
    engine = FaceTrackAssociation()

    people = [
        person(10, (100, 50, 300, 450)),
        person(20, (150, 50, 350, 450)),
        person(30, (400, 50, 600, 450)),
    ]

    faces = face_array(
        face(180, 70),
        face(460, 70),
    )

    result = engine.associate(people, faces)

    assert len(result.matches) == 1
    assert result.matches[0].track_id == 30
    assert result.ambiguous_face_indices == (0,)
    assert set(result.ambiguous_track_ids) == {10, 20}