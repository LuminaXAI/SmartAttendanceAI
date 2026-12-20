from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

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
)
from src.day_finalizer import finalize_workday


WORK_DATE = date(2026, 12, 8)
ZONE = ZoneInfo("Asia/Aden")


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


def local_time(hour, minute):
    return datetime.combine(
        WORK_DATE,
        time(hour, minute),
        tzinfo=ZONE,
    ).astimezone(timezone.utc)


def add_event(db, event_type, hour, minute, decision="accepted"):
    return record_attendance_event(
        db,
        employee_code="TEST-001",
        event_type=event_type,
        occurred_at_utc=local_time(hour, minute),
        confidence=0.85,
        camera_id="TEST-CAMERA",
        decision_status=decision,
    )


def finalize(db, hour=17, minute=0):
    return finalize_workday(
        db,
        work_date=WORK_DATE,
        now_utc=local_time(hour, minute),
    )


def test_employee_without_events_becomes_absent(db):
    result = finalize(db)

    day = db.query(AttendanceDay).one()

    assert day.status == "absent"
    assert result["absent"] == 1
    assert result["created"] == 1


def test_finalization_before_shift_end_is_skipped(db):
    result = finalize(db, hour=15, minute=59)

    assert result["not_due"] == 1
    assert db.query(AttendanceDay).count() == 0


def test_checkin_without_checkout_becomes_incomplete(db):
    add_event(db, "check_in", 8, 0)

    result = finalize(db)

    day = db.query(AttendanceDay).one()

    assert day.status == "incomplete"
    assert result["incomplete"] == 1


def test_complete_attendance_becomes_present(db):
    add_event(db, "check_in", 8, 0)
    add_event(db, "check_out", 16, 0)

    result = finalize(db)

    day = db.query(AttendanceDay).one()

    assert day.status == "present"
    assert day.worked_minutes == 480
    assert result["present"] == 1


def test_late_arrival_remains_late_after_finalization(db):
    add_event(db, "check_in", 8, 11)
    add_event(db, "check_out", 16, 0)

    result = finalize(db)

    day = db.query(AttendanceDay).one()

    assert day.status == "late"
    assert day.minutes_late == 11
    assert result["late"] == 1


def test_review_event_is_not_auto_approved(db):
    add_event(
        db,
        "check_in",
        8,
        0,
        decision="needs_review",
    )

    result = finalize(db)

    day = db.query(AttendanceDay).one()

    assert day.status == "needs_review"
    assert result["needs_review"] == 1


def test_repeated_finalization_does_not_duplicate_daily_row(db):
    first = finalize(db)
    second = finalize(db)

    assert first["created"] == 1
    assert second["created"] == 0
    assert db.query(AttendanceDay).count() == 1
    assert db.query(AttendanceDay).one().status == "absent"

def test_finalization_can_be_rolled_back(db):
    result = finalize_workday(
        db,
        work_date=WORK_DATE,
        now_utc=local_time(17, 0),
        commit=False,
    )

    assert result["absent"] == 1
    assert db.query(AttendanceDay).count() == 1

    db.rollback()

    assert db.query(AttendanceDay).count() == 0