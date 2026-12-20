import pytest

from src.gate import GateLine, GateCrossingDetector


def make_detector(**kwargs):
    gate = GateLine(
        start=(100, 100),
        end=(300, 100),
        hysteresis_px=5,
    )

    return GateCrossingDetector(
        gate,
        confirm_frames=3,
        **kwargs,
    )


def test_a_to_b_crossing_is_confirmed():
    detector = make_detector()

    points = [
        (200, 60),
        (200, 80),
        (200, 96),
        (200, 106),
        (200, 112),
        (200, 120),
    ]

    events = []

    for index, point in enumerate(points, start=1):
        event = detector.update(
            "person-1",
            point,
            timestamp=float(index),
        )

        if event is not None:
            events.append(event)

    assert len(events) == 1
    assert events[0].direction == "A_TO_B"
    assert events[0].track_id == "person-1"
    assert events[0].crossing_point == pytest.approx((200, 100))


def test_b_to_a_crossing_is_confirmed():
    detector = make_detector()

    points = [
        (200, 145),
        (200, 125),
        (200, 106),
        (200, 94),
        (200, 88),
        (200, 80),
    ]

    event = None

    for index, point in enumerate(points, start=1):
        result = detector.update(
            7,
            point,
            timestamp=float(index),
        )

        if result is not None:
            event = result

    assert event is not None
    assert event.direction == "B_TO_A"
    assert event.crossing_point == pytest.approx((200, 100))


def test_staying_on_same_side_does_not_emit():
    detector = make_detector()

    for index, y in enumerate(
        [40, 50, 60, 70, 80, 90],
        start=1,
    ):
        event = detector.update(
            1,
            (200, y),
            timestamp=float(index),
        )

        assert event is None


def test_dead_zone_jitter_does_not_emit():
    detector = make_detector()

    points = [
        (200, 80),
        (200, 98),
        (200, 102),
        (200, 104),
        (200, 96),
        (200, 94),
    ]

    for index, point in enumerate(points, start=1):
        event = detector.update(
            2,
            point,
            timestamp=float(index),
        )

        assert event is None


def test_crossing_outside_finite_gate_is_ignored():
    detector = make_detector()

    points = [
        (40, 60),
        (40, 130),
        (40, 145),
        (40, 155),
    ]

    for index, point in enumerate(points, start=1):
        event = detector.update(
            3,
            point,
            timestamp=float(index),
        )

        assert event is None


def test_tracking_gap_reinitializes_without_fake_crossing():
    detector = make_detector(max_gap_seconds=2.0)

    assert detector.update(
        4,
        (200, 60),
        timestamp=1.0,
    ) is None

    event = detector.update(
        4,
        (200, 140),
        timestamp=5.0,
    )

    assert event is None


def test_people_have_independent_tracking_states():
    detector = make_detector()

    assert detector.update(
        "A",
        (160, 60),
        timestamp=1.0,
    ) is None

    assert detector.update(
        "B",
        (240, 140),
        timestamp=1.0,
    ) is None

    assert detector.update(
        "A",
        (160, 110),
        timestamp=2.0,
    ) is None

    assert detector.update(
        "A",
        (160, 120),
        timestamp=3.0,
    ) is None

    event = detector.update(
        "A",
        (160, 130),
        timestamp=4.0,
    )

    assert event is not None
    assert event.track_id == "A"
    assert event.direction == "A_TO_B"

    # Person B did not cross the line.
    assert detector.active_track_count == 2


def test_prune_removes_stale_tracks():
    detector = make_detector(max_gap_seconds=2.0)

    detector.update(10, (150, 50), timestamp=1.0)
    detector.update(11, (250, 50), timestamp=1.0)

    removed = detector.prune(timestamp=4.0)

    assert removed == 2
    assert detector.active_track_count == 0


def test_degenerate_gate_is_rejected():
    with pytest.raises(ValueError):
        GateLine(
            start=(100, 100),
            end=(100, 100),
        )


def test_invalid_centroid_is_rejected():
    detector = make_detector()

    with pytest.raises(ValueError):
        detector.update(
            1,
            (float("nan"), 100),
            timestamp=1.0,
        )


def test_crossing_is_not_repeated_after_confirmation():
    detector = make_detector()

    points = [
        (200, 60),
        (200, 106),
        (200, 112),
        (200, 120),
        (200, 130),
        (200, 140),
    ]

    events = []

    for index, point in enumerate(points, start=1):
        event = detector.update(
            20,
            point,
            timestamp=float(index),
        )

        if event is not None:
            events.append(event)

    assert len(events) == 1