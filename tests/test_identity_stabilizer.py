import pytest

from src.gate.identity_stabilizer import (
    TrackIdentityStabilizer,
    IdentityStabilizerError,
)


def employee(code="TEST-001", name="Test Employee"):
    return {
        "employee_code": code,
        "full_name": name,
    }


def match(stabilizer, track_id=1, code="TEST-001", score=0.85):
    return stabilizer.observe(
        track_id,
        result="MATCH",
        employee=employee(code),
        similarity=score,
    )


def test_identity_requires_five_consistent_matches():
    stabilizer = TrackIdentityStabilizer()

    for index in range(4):
        decision = match(stabilizer)

        assert decision.status == "IDENTITY_PENDING"

    decision = match(stabilizer)

    assert decision.status == "IDENTITY_STABLE"
    assert decision.employee_code == "TEST-001"
    assert decision.matching_observations == 5


def test_identity_is_not_stable_after_four_of_seven():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(4):
        match(stabilizer)

    for _ in range(3):
        stabilizer.observe(1, result="UNKNOWN")

    decision = match(stabilizer)

    assert decision.status == "IDENTITY_PENDING"
    assert decision.employee_code is None


def test_conflicting_employee_matches_do_not_stabilize():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(4):
        match(stabilizer, code="TEST-001")

    for _ in range(3):
        match(stabilizer, code="TEST-002")

    decision = match(stabilizer, code="TEST-002")

    assert decision.status == "IDENTITY_PENDING"


def test_latest_unknown_invalidates_current_stable_decision():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(5):
        match(stabilizer)

    decision = stabilizer.observe(
        1,
        result="UNKNOWN",
    )

    assert decision.status == "UNKNOWN"
    assert decision.employee_code is None


def test_ambiguous_observation_is_not_stable():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(5):
        match(stabilizer)

    decision = stabilizer.observe(
        1,
        result="AMBIGUOUS",
    )

    assert decision.status == "AMBIGUOUS"
    assert decision.employee_code is None


def test_different_tracks_have_independent_histories():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(5):
        match(stabilizer, track_id=1, code="TEST-001")

    for _ in range(4):
        match(stabilizer, track_id=2, code="TEST-002")

    decision = match(
        stabilizer,
        track_id=2,
        code="TEST-002",
    )

    assert decision.status == "IDENTITY_STABLE"
    assert decision.employee_code == "TEST-002"


def test_forget_clears_only_selected_track():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(5):
        match(stabilizer, track_id=1)
        match(stabilizer, track_id=2)

    assert stabilizer.forget(1) is True

    decision = match(stabilizer, track_id=1)

    assert decision.status == "IDENTITY_PENDING"

    other = match(stabilizer, track_id=2)

    assert other.status == "IDENTITY_STABLE"


def test_observation_window_discards_old_votes():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(5):
        match(stabilizer, code="TEST-001")

    for _ in range(5):
        match(stabilizer, code="TEST-002")

    decision = match(stabilizer, code="TEST-002")

    assert decision.status == "IDENTITY_STABLE"
    assert decision.employee_code == "TEST-002"


def test_missing_face_association_resets_latest_decision():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(5):
        match(stabilizer)

    decision = stabilizer.observe(
        1,
        result="NO_ASSOCIATION",
    )

    assert decision.status == "NO_ASSOCIATION"
    assert decision.employee_code is None


def test_invalid_similarity_is_rejected():
    stabilizer = TrackIdentityStabilizer()

    with pytest.raises(IdentityStabilizerError):
        match(stabilizer, score=float("nan"))


def test_invalid_employee_data_is_rejected():
    stabilizer = TrackIdentityStabilizer()

    with pytest.raises(IdentityStabilizerError):
        stabilizer.observe(
            1,
            result="MATCH",
            employee={"employee_code": ""},
            similarity=0.90,
        )


def test_reset_clears_all_tracks():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(5):
        match(stabilizer)

    stabilizer.reset()

    decision = match(stabilizer)

    assert decision.status == "IDENTITY_PENDING"
    assert decision.matching_observations == 1


def test_tied_employee_votes_are_not_stable():
    stabilizer = TrackIdentityStabilizer()

    for _ in range(3):
        match(stabilizer, code="TEST-001")

    for _ in range(3):
        match(stabilizer, code="TEST-002")

    decision = match(stabilizer, code="TEST-002")

    assert decision.status == "IDENTITY_PENDING"