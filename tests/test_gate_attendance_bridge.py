from datetime import date, datetime, time, timezone

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.database import Base, Employee, AttendanceEvent
from src.scheduling import (
    WorkSchedule,
    ScheduleWorkday,
    EmployeeSchedule,
    AttendanceDay,
)
from src.gate.crossing_detector import GateCrossing
from src.gate.gate_attendance_bridge import (
    GateAttendanceBridge,
    GateAttendanceBridgeError,
)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    with Session(engine) as session:
        employee = Employee(
            employee_code="TEST-001",
            full_name="Test Employee",
            is_active=True,
        )
        session.add(employee)
        session.flush()

        schedule = WorkSchedule(
            name="Test Schedule",
            timezone="Asia/Aden",
            start_time=time(8, 0),
            end_time=time(16, 0),
            grace_minutes=10,
            is_active=True,
        )
        session.add(schedule)
        session.flush()

        session.add(
            ScheduleWorkday(
                schedule_id=schedule.id,
                weekday=1,
            )
        )

        session.add(
            EmployeeSchedule(
                employee_id=employee.id,
                schedule_id=schedule.id,
                effective_from=date(2026, 12, 1),
                effective_to=None,
            )
        )

        session.commit()

        yield session

    Base.metadata.drop_all(engine)
    engine.dispose()


def crossing(track_id=1, direction="A_TO_B"):
    if direction == "A_TO_B":
        from_side, to_side = -1, 1
    else:
        from_side, to_side = 1, -1

    return GateCrossing(
        track_id=track_id,
        direction=direction,
        crossing_point=(320.0, 240.0),
        timestamp=10.0,
        confirmed_at=10.2,
        from_side=from_side,
        to_side=to_side,
    )


def verification(
    track_id=1,
    status="VERIFIED",
    employee_code="TEST-001",
    identity_score=0.85,
    pad_passed=True,
    sample_count=10,
    real_vote_rate=1.0,
    challenge_action="complete",
):
    return {
        "status": status,
        "track_id": track_id,
        "employee": {
            "employee_code": employee_code,
            "full_name": "Test Employee",
        },
        "identity_score": identity_score,
        "pad_metrics": {
            "passed": pad_passed,
            "sample_count": sample_count,
            "real_vote_rate": real_vote_rate,
            "median_probabilities": [0.01, 0.94, 0.05],
        },
        "challenge_action": challenge_action,
    }


def occurred(hour=5, minute=0):
    # December 8, 2026 is Tuesday.
    # Asia/Aden is UTC+3.
    return datetime(
        2026, 12, 8, hour, minute,
        tzinfo=timezone.utc,
    )


def test_verified_entry_is_saved_for_review(db):
    bridge = GateAttendanceBridge()

    receipt = bridge.record_crossing(
        db,
        crossing=crossing(),
        verification=verification(),
        occurred_at_utc=occurred(),
        camera_id="MAIN-ENTRANCE",
    )

    assert receipt.event_id is not None
    assert receipt.event_type == "check_in"
    assert receipt.decision_status == "needs_review"
    assert receipt.duplicate is False

    event = db.query(AttendanceEvent).one()

    assert event.employee_id == 1
    assert event.event_type == "check_in"
    assert event.decision_status == "needs_review"
    assert event.camera_id == "MAIN-ENTRANCE"

    day = db.query(AttendanceDay).one()
    assert day.status == "needs_review"


def test_verified_exit_is_saved_after_entry(db):
    bridge = GateAttendanceBridge()

    bridge.record_crossing(
        db,
        crossing=crossing(1, "A_TO_B"),
        verification=verification(1),
        occurred_at_utc=occurred(5, 0),
        camera_id="MAIN-ENTRANCE",
    )

    receipt = bridge.record_crossing(
        db,
        crossing=crossing(1, "B_TO_A"),
        verification=verification(1),
        occurred_at_utc=occurred(13, 0),
        camera_id="MAIN-ENTRANCE",
    )

    assert receipt.event_type == "check_out"
    assert db.query(AttendanceEvent).count() == 2


def test_duplicate_entry_uses_existing_attendance_service_rule(db):
    bridge = GateAttendanceBridge()

    first = bridge.record_crossing(
        db,
        crossing=crossing(),
        verification=verification(),
        occurred_at_utc=occurred(5, 0),
        camera_id="MAIN-ENTRANCE",
    )

    second = bridge.record_crossing(
        db,
        crossing=crossing(),
        verification=verification(),
        occurred_at_utc=occurred(5, 1),
        camera_id="MAIN-ENTRANCE",
    )

    assert first.event_id == second.event_id
    assert second.duplicate is True
    assert db.query(AttendanceEvent).count() == 1


def test_unverified_face_is_rejected_without_database_write(db):
    bridge = GateAttendanceBridge()

    with pytest.raises(GateAttendanceBridgeError):
        bridge.record_crossing(
            db,
            crossing=crossing(),
            verification=verification(status="UNKNOWN"),
            occurred_at_utc=occurred(),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0


def test_track_id_mismatch_is_rejected(db):
    bridge = GateAttendanceBridge()

    with pytest.raises(GateAttendanceBridgeError):
        bridge.record_crossing(
            db,
            crossing=crossing(track_id=1),
            verification=verification(track_id=2),
            occurred_at_utc=occurred(),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0


def test_failed_pad_is_rejected(db):
    bridge = GateAttendanceBridge()

    with pytest.raises(GateAttendanceBridgeError):
        bridge.record_crossing(
            db,
            crossing=crossing(),
            verification=verification(pad_passed=False),
            occurred_at_utc=occurred(),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0


def test_insufficient_pad_samples_are_rejected(db):
    bridge = GateAttendanceBridge()

    with pytest.raises(GateAttendanceBridgeError):
        bridge.record_crossing(
            db,
            crossing=crossing(),
            verification=verification(sample_count=5),
            occurred_at_utc=occurred(),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0


def test_incomplete_liveness_challenge_is_rejected(db):
    bridge = GateAttendanceBridge()

    with pytest.raises(GateAttendanceBridgeError):
        bridge.record_crossing(
            db,
            crossing=crossing(),
            verification=verification(challenge_action="blink"),
            occurred_at_utc=occurred(),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0


def test_low_identity_score_is_rejected(db):
    bridge = GateAttendanceBridge()

    with pytest.raises(GateAttendanceBridgeError):
        bridge.record_crossing(
            db,
            crossing=crossing(),
            verification=verification(identity_score=0.40),
            occurred_at_utc=occurred(),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0


def test_naive_datetime_is_rejected(db):
    bridge = GateAttendanceBridge()

    with pytest.raises(GateAttendanceBridgeError):
        bridge.record_crossing(
            db,
            crossing=crossing(),
            verification=verification(),
            occurred_at_utc=datetime(2026, 12, 8, 5, 0),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0


def test_checkout_without_checkin_is_rejected(db):
    bridge = GateAttendanceBridge()

    from src.attendance_service import AttendanceServiceError

    with pytest.raises(AttendanceServiceError):
        bridge.record_crossing(
            db,
            crossing=crossing(direction="B_TO_A"),
            verification=verification(),
            occurred_at_utc=occurred(13, 0),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0


def test_invalid_pad_class_probabilities_are_rejected(db):
    bridge = GateAttendanceBridge()

    result = verification()
    result["pad_metrics"]["median_probabilities"] = [
        0.90, 0.05, 0.05
    ]

    with pytest.raises(GateAttendanceBridgeError):
        bridge.record_crossing(
            db,
            crossing=crossing(),
            verification=result,
            occurred_at_utc=occurred(),
            camera_id="MAIN-ENTRANCE",
        )

    assert db.query(AttendanceEvent).count() == 0

def test_reverse_configured_direction_is_respected(db):
    bridge = GateAttendanceBridge(
        entry_direction="B_TO_A"
    )

    entry = bridge.record_crossing(
        db,
        crossing=crossing(direction="B_TO_A"),
        verification=verification(),
        occurred_at_utc=occurred(5, 0),
        camera_id="MAIN-ENTRANCE",
    )

    exit_event = bridge.record_crossing(
        db,
        crossing=crossing(direction="A_TO_B"),
        verification=verification(),
        occurred_at_utc=occurred(13, 0),
        camera_id="MAIN-ENTRANCE",
    )

    assert entry.event_type == "check_in"
    assert exit_event.event_type == "check_out"


def test_invalid_configured_entry_direction_is_rejected():
    with pytest.raises(GateAttendanceBridgeError):
        GateAttendanceBridge(entry_direction="LEFT_TO_RIGHT")