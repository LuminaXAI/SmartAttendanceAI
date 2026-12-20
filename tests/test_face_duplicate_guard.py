import numpy as np
import pytest

from src.face_enrollment_service import (
    DUPLICATE_MATCH_THRESHOLD,
    compare_with_registered_faces,
    normalize_feature,
)


def make_vector(index):
    vector = np.zeros(128, dtype=np.float32)
    vector[index] = 1.0
    return vector


def test_same_registered_face_is_detected():
    registered = {
        1: {
            "employee_code": "TEST-001",
            "full_name": "DEMO_USER",
            "vectors": [make_vector(0)],
        }
    }

    match, score = compare_with_registered_faces(
        make_vector(0),
        registered,
    )

    assert match is not None
    assert match["full_name"] == "DEMO_USER"
    assert match["employee_code"] == "TEST-001"
    assert score == pytest.approx(1.0)


def test_unrelated_orthogonal_face_is_not_matched():
    registered = {
        1: {
            "employee_code": "TEST-001",
            "full_name": "DEMO_USER",
            "vectors": [make_vector(0)],
        }
    }

    match, score = compare_with_registered_faces(
        make_vector(1),
        registered,
    )

    assert match is None
    assert score == pytest.approx(0.0)


def test_below_threshold_similarity_does_not_trigger_duplicate():
    candidate = np.zeros(128, dtype=np.float32)
    candidate[0] = 0.49
    candidate[1] = np.sqrt(1.0 - 0.49 ** 2)

    registered = {
        1: {
            "employee_code": "TEST-001",
            "full_name": "DEMO_USER",
            "vectors": [make_vector(0)],
        }
    }

    match, score = compare_with_registered_faces(
        candidate,
        registered,
    )

    assert score == pytest.approx(0.49, abs=1e-5)
    assert score < DUPLICATE_MATCH_THRESHOLD
    assert match is None


def test_best_of_multiple_employee_templates_is_used():
    registered = {
        1: {
            "employee_code": "TEST-001",
            "full_name": "DEMO_USER",
            "vectors": [
                make_vector(1),
                make_vector(0),
                make_vector(2),
            ],
        }
    }

    match, score = compare_with_registered_faces(
        make_vector(0),
        registered,
    )

    assert match is not None
    assert match["employee_code"] == "TEST-001"
    assert score == pytest.approx(1.0)


def test_empty_database_allows_identity_screening_to_continue():
    match, score = compare_with_registered_faces(
        make_vector(0),
        {},
    )

    assert match is None
    assert score is None


def test_invalid_live_vector_is_rejected():
    invalid = np.zeros(128, dtype=np.float32)

    with pytest.raises(ValueError):
        normalize_feature(invalid)


def test_invalid_vector_dimension_is_rejected():
    invalid = np.zeros(64, dtype=np.float32)

    with pytest.raises(ValueError):
        normalize_feature(invalid)