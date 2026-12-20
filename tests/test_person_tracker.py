import numpy as np
import pytest

from src.gate.person_tracker import PersonTracker


def detection(x1, y1, x2, y2, score=0.95):
    return np.array(
        [x1, y1, x2, y2] + [0.0] * 8 + [score],
        dtype=np.float32,
    )


def detections(*boxes):
    if not boxes:
        return np.empty((0, 13), dtype=np.float32)

    return np.stack(boxes)


def test_new_detection_gets_track_id():
    tracker = PersonTracker()

    tracks = tracker.update(
        detections(detection(10, 10, 80, 160)),
        timestamp=1.0,
    )

    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].age == 1


def test_track_id_survives_small_movement():
    tracker = PersonTracker(max_center_distance_px=100)

    first = tracker.update(
        detections(detection(10, 10, 80, 160)),
        timestamp=1.0,
    )

    second = tracker.update(
        detections(detection(20, 12, 90, 162)),
        timestamp=2.0,
    )

    assert first[0].track_id == second[0].track_id
    assert second[0].age == 2


def test_two_people_get_independent_track_ids():
    tracker = PersonTracker()

    tracks = tracker.update(
        detections(
            detection(10, 10, 80, 160),
            detection(300, 10, 370, 160),
        ),
        timestamp=1.0,
    )

    assert len(tracks) == 2
    assert tracks[0].track_id != tracks[1].track_id


def test_missing_track_is_retained_temporarily():
    tracker = PersonTracker(max_missed_frames=2)

    tracker.update(
        detections(detection(10, 10, 80, 160)),
        timestamp=1.0,
    )

    tracks = tracker.update(
        detections(),
        timestamp=2.0,
    )

    assert tracks == []
    assert tracker.active_track_count == 1


def test_track_is_removed_after_max_missed_frames():
    tracker = PersonTracker(max_missed_frames=1)

    tracker.update(
        detections(detection(10, 10, 80, 160)),
        timestamp=1.0,
    )

    tracker.update(detections(), timestamp=2.0)
    tracker.update(detections(), timestamp=3.0)

    assert tracker.active_track_count == 0
    assert tracker.last_removed_ids == [1]


def test_new_person_gets_new_id_after_old_track_expires():
    tracker = PersonTracker(max_missed_frames=0)

    first = tracker.update(
        detections(detection(10, 10, 80, 160)),
        timestamp=1.0,
    )

    tracker.update(detections(), timestamp=2.0)

    second = tracker.update(
        detections(detection(300, 10, 370, 160)),
        timestamp=3.0,
    )

    assert first[0].track_id == 1
    assert second[0].track_id == 2


def test_empty_detection_array_is_supported():
    tracker = PersonTracker()

    tracks = tracker.update(
        np.empty((0, 13), dtype=np.float32),
        timestamp=1.0,
    )

    assert tracks == []


def test_invalid_detection_shape_is_rejected():
    tracker = PersonTracker()

    with pytest.raises(ValueError):
        tracker.update(
            np.zeros((2, 5), dtype=np.float32),
            timestamp=1.0,
        )


def test_invalid_box_is_skipped():
    tracker = PersonTracker()

    tracks = tracker.update(
        detections(detection(20, 20, 10, 10)),
        timestamp=1.0,
    )

    assert tracks == []
    assert tracker.active_track_count == 0


def test_invalid_timestamp_order_is_rejected():
    tracker = PersonTracker()

    tracker.update(
        detections(detection(10, 10, 80, 160)),
        timestamp=2.0,
    )

    with pytest.raises(ValueError):
        tracker.update(
            detections(),
            timestamp=1.0,
        )


def test_reset_clears_tracks_and_restarts_ids():
    tracker = PersonTracker()

    first = tracker.update(
        detections(detection(10, 10, 80, 160)),
        timestamp=1.0,
    )

    tracker.reset()

    second = tracker.update(
        detections(detection(300, 10, 370, 160)),
        timestamp=1.0,
    )

    assert first[0].track_id == 1
    assert second[0].track_id == 1
    assert tracker.active_track_count == 1