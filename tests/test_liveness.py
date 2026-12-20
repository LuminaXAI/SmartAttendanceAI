import pytest

from src.liveness import LivenessChallenge


def test_blink_requires_close_then_reopen():
    challenge = LivenessChallenge(
        0.50,
        ["blink", "turn"],
    )

    challenge.update_blink(0.8, 0.9)

    assert challenge.action == "blink"
    assert not challenge.complete

    challenge.update_blink(0.1, 0.1)

    assert challenge.action == "turn"
    assert not challenge.complete


def test_blink_requires_both_eyes_to_close():
    challenge = LivenessChallenge(
        0.50,
        ["blink", "turn"],
    )

    challenge.update_blink(0.9, 0.1)
    challenge.update_blink(0.1, 0.1)

    assert challenge.action == "blink"


def test_blink_without_reopening_does_not_complete():
    challenge = LivenessChallenge(
        0.50,
        ["blink", "turn"],
    )

    challenge.update_blink(0.9, 0.9)

    assert challenge.action == "blink"
    assert not challenge.complete


def test_head_turn_requires_two_opposite_movements():
    challenge = LivenessChallenge(
        0.50,
        ["turn", "blink"],
    )

    challenge.update_head_ratio(0.60)

    assert challenge.first_turn_direction == 1
    assert not challenge.center_returned

    challenge.update_head_ratio(0.50)

    assert challenge.center_returned
    assert challenge.action == "turn"

    challenge.update_head_ratio(0.40)

    assert challenge.action == "blink"


def test_head_turn_without_center_return_is_not_complete():
    challenge = LivenessChallenge(
        0.50,
        ["turn", "blink"],
    )

    challenge.update_head_ratio(0.60)
    challenge.update_head_ratio(0.40)

    assert not challenge.center_returned
    assert challenge.action == "turn"


def test_head_turn_without_opposite_movement_is_not_complete():
    challenge = LivenessChallenge(
        0.50,
        ["turn", "blink"],
    )

    challenge.update_head_ratio(0.60)
    challenge.update_head_ratio(0.50)
    challenge.update_head_ratio(0.57)

    assert challenge.action == "turn"


def test_complete_after_all_challenges():
    challenge = LivenessChallenge(
        0.50,
        ["blink", "turn"],
    )

    challenge.update_blink(0.9, 0.9)
    challenge.update_blink(0.1, 0.1)

    challenge.update_head_ratio(0.60)
    challenge.update_head_ratio(0.50)
    challenge.update_head_ratio(0.40)

    assert challenge.complete
    assert challenge.action == "complete"


def test_invalid_calibration_is_rejected():
    with pytest.raises(ValueError):
        LivenessChallenge(float("nan"))


def test_invalid_challenge_sequence_is_rejected():
    with pytest.raises(ValueError):
        LivenessChallenge(0.5, ["blink", "blink"])


def test_invalid_blink_scores_are_ignored():
    challenge = LivenessChallenge(
        0.5,
        ["blink", "turn"],
    )

    challenge.update_blink(float("nan"), 0.9)

    assert challenge.action == "blink"


def test_invalid_head_ratio_is_ignored():
    challenge = LivenessChallenge(
        0.5,
        ["turn", "blink"],
    )

    challenge.update_head_ratio(float("nan"))

    assert challenge.first_turn_direction is None