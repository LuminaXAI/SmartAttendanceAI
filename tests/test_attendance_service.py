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
from src.attendance_service import (
    record_attendance_event,
    AttendanceServiceError,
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


def utc(hour, minute):
    # Asia/Aden is UTC+3.
    return datetime(
        2026, 12, 8, hour - 3, minute,
        tzinfo=timezone.utc,
    )


def record(db, kind, hour, minute, status="accepted"):
    return record_attendance_event(
        db,
        employee_code="TEST-001",
        event_type=kind,
        occurred_at_utc=utc(hour, minute),
        confidence=0.85,
        camera_id="TEST-CAMERA",
        decision_status=status,
    )


def test_checkin_is_saved(db):
    event, duplicate = record(db, "check_in", 8, 0)

    assert event.id is not None
    assert event.event_type == "check_in"
    assert duplicate is False

    day = db.query(AttendanceDay).one()
    assert day.status == "pending"


def test_duplicate_checkin_is_suppressed(db):
    first, _ = record(db, "check_in", 8, 0)
    second, duplicate = record(db, "check_in", 8, 1)

    assert duplicate is True
    assert second.id == first.id
    assert db.query(AttendanceEvent).count() == 1


def test_checkout_requires_checkin(db):
    with pytest.raises(AttendanceServiceError):
        record(db, "check_out", 16, 0)


def test_checkout_updates_daily_summary(db):
    record(db, "check_in", 8, 0)
    event, duplicate = record(db, "check_out", 16, 0)

    day = db.query(AttendanceDay).one()

    assert duplicate is False
    assert event.event_type == "check_out"
    assert day.status == "present"
    assert day.worked_minutes == 480


def test_review_event_is_not_automatically_approved(db):
    event, _ = record(
        db, "check_in", 8, 0, status="needs_review"
    )

    day = db.query(AttendanceDay).one()

    assert event.decision_status == "needs_review"
    assert day.status == "needs_review"


def test_checkout_before_checkin_is_rejected(db):
    with pytest.raises(AttendanceServiceError):
        record(db, "check_out", 16, 0)


def test_duplicate_checkout_is_suppressed(db):
    record(db, "check_in", 8, 0)
    first, _ = record(db, "check_out", 16, 0)
    second, duplicate = record(db, "check_out", 16, 1)

    assert duplicate is True
    assert second.id == first.id
    assert db.query(AttendanceEvent).count() == 2


def test_unknown_employee_is_rejected(db):
    with pytest.raises(AttendanceServiceError):
        record_attendance_event(
            db,
            employee_code="UNKNOWN",
            event_type="check_in",
            occurred_at_utc=utc(8, 0),
            confidence=0.85,
        )