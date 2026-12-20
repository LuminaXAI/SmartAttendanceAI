import numpy as np
import pytest
from types import SimpleNamespace

from src.gate.upper_body_circle_association import (
    CircleAssociationError,
    UpperBodyCircle,
    UpperBodyCircleAssociator,
    make_upper_body_circle,
)


def person(track_id):
    return SimpleNamespace(track_id=track_id)


def circle(track_id, center=(100.0, 100.0), radius=100.0):
    return UpperBodyCircle(
        track_id=track_id,
        center=center,
        radius=radius,
    )


def detection_row(
    shoulder=(100.0, 100.0),
    upper=(100.0, 200.0),
    score=0.95,
):
    row = np.zeros(13, dtype=np.float32)

    row[:4] = [20, 20, 180, 400]

    landmarks = [
        [100, 250],
        [100, 200],
        list(shoulder),
        list(upper),
    ]

    row[4:12] = np.asarray(
        landmarks,
        dtype=np.float32,
    ).reshape(-1)

    row[12] = score

    return row


def face(
    center=(100.0, 70.0),
    width=30.0,
    height=40.0,
    confidence=0.95,
):
    x = center[0] - width / 2.0
    y = center[1] - height / 2.0

    row = np.zeros(15, dtype=np.float32)
    row[:4] = [x, y, width, height]
    row[14] = confidence

    return row


def test_build_circle_uses_shoulder_and_upper_body_landmarks():
    result = make_upper_body_circle(
        1,
        detection_row(
            shoulder=(100, 100),
            upper=(100, 200),
        ),
        640,
        480,
    )

    assert result is not None
    assert result.track_id == 1
    assert result.center == (100.0, 100.0)
    assert result.radius == pytest.approx(100.0)


def test_invalid_detection_box_is_rejected():
    row = detection_row()
    row[:4] = [200, 200, 100, 300]

    assert make_upper_body_circle(
        1, row, 640, 480
    ) is None


def test_non_finite_landmarks_are_rejected():
    row = detection_row()
    row[8] = np.nan

    assert make_upper_body_circle(
        1, row, 640, 480
    ) is None


def test_too_small_circle_is_rejected():
    row = detection_row(
        shoulder=(100, 100),
        upper=(100, 110),
    )

    assert make_upper_body_circle(
        1, row, 640, 480
    ) is None


def test_too_large_circle_is_rejected():
    row = detection_row(
        shoulder=(100, 100),
        upper=(100, 900),
    )

    assert make_upper_body_circle(
        1, row, 640, 480
    ) is None


def test_one_face_matches_one_track():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1)],
        {1: circle(1)},
        np.asarray([face()]),
    )

    assert len(result.matches) == 1
    assert result.matches[0].track_id == 1
    assert result.matches[0].face_index == 0
    assert result.ambiguous_face_indices == ()


def test_face_outside_center_distance_is_unmatched():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1)],
        {1: circle(1)},
        np.asarray([
            face(center=(250, 70))
        ]),
    )

    assert result.matches == ()
    assert result.unmatched_face_indices == (0,)
    assert result.unmatched_track_ids == (1,)


def test_face_confidence_below_threshold_is_rejected():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1)],
        {1: circle(1)},
        np.asarray([
            face(confidence=0.70)
        ]),
    )

    assert result.matches == ()
    assert result.unmatched_face_indices == (0,)


def test_face_too_small_for_circle_is_rejected():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1)],
        {1: circle(1)},
        np.asarray([
            face(height=10)
        ]),
    )

    assert result.matches == ()


def test_face_too_large_for_circle_is_rejected():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1)],
        {1: circle(1)},
        np.asarray([
            face(height=90)
        ]),
    )

    assert result.matches == ()


def test_two_people_and_two_faces_are_matched_one_to_one():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1), person(2)],
        {
            1: circle(1, center=(100, 100)),
            2: circle(2, center=(300, 100)),
        },
        np.asarray([
            face(center=(100, 70)),
            face(center=(300, 70)),
        ]),
    )

    assert {
        (item.face_index, item.track_id)
        for item in result.matches
    } == {
        (0, 1),
        (1, 2),
    }

    assert result.ambiguous_face_indices == ()
    assert result.ambiguous_track_ids == ()


def test_face_inside_two_circles_is_ambiguous():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1), person(2)],
        {
            1: circle(1, center=(100, 100)),
            2: circle(2, center=(120, 100)),
        },
        np.asarray([
            face(center=(110, 70))
        ]),
    )

    assert result.matches == ()
    assert result.ambiguous_face_indices == (0,)
    assert set(result.ambiguous_track_ids) == {1, 2}


def test_two_faces_inside_one_circle_are_ambiguous():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1)],
        {1: circle(1)},
        np.asarray([
            face(center=(95, 70)),
            face(center=(105, 70)),
        ]),
    )

    assert result.matches == ()
    assert set(result.ambiguous_face_indices) == {0, 1}
    assert result.ambiguous_track_ids == (1,)


def test_person_without_circle_is_unmatched():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1)],
        {},
        np.asarray([face()]),
    )

    assert result.matches == ()
    assert result.unmatched_face_indices == (0,)
    assert result.unmatched_track_ids == (1,)


def test_none_faces_returns_unmatched_tracks():
    associator = UpperBodyCircleAssociator()

    result = associator.associate(
        [person(1)],
        {1: circle(1)},
        None,
    )

    assert result.matches == ()
    assert result.unmatched_face_indices == ()
    assert result.unmatched_track_ids == (1,)


def test_unknown_circle_track_id_is_rejected():
    associator = UpperBodyCircleAssociator()

    with pytest.raises(CircleAssociationError):
        associator.associate(
            [person(1)],
            {2: circle(2)},
            np.asarray([face()]),
        )


def test_circle_dictionary_key_must_match_circle_track_id():
    associator = UpperBodyCircleAssociator()

    with pytest.raises(CircleAssociationError):
        associator.associate(
            [person(1)],
            {1: circle(2)},
            np.asarray([face()]),
        )


def test_duplicate_track_ids_are_rejected():
    associator = UpperBodyCircleAssociator()

    with pytest.raises(CircleAssociationError):
        associator.associate(
            [person(1), person(1)],
            {1: circle(1)},
            np.asarray([face()]),
        )


def test_invalid_face_shape_is_rejected():
    associator = UpperBodyCircleAssociator()

    with pytest.raises(CircleAssociationError):
        associator.associate(
            [person(1)],
            {1: circle(1)},
            np.zeros((1, 14), dtype=np.float32),
        )


def test_invalid_associator_limits_are_rejected():
    with pytest.raises(CircleAssociationError):
        UpperBodyCircleAssociator(
            max_center_distance_ratio=0
        )

    with pytest.raises(CircleAssociationError):
        UpperBodyCircleAssociator(
            min_face_height_ratio=0.9,
            max_face_height_ratio=0.5,
        )
