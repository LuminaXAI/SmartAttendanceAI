import math
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from src.database import (
    Employee,
    AttendanceEvent,
)
from src.scheduling import (
    WorkSchedule,
    ScheduleWorkday,
    EmployeeSchedule,
    AttendanceDay,
)
from src.attendance_rules import evaluate_day


DUPLICATE_WINDOW_SECONDS = 120


class AttendanceServiceError(ValueError):
    pass


def _resolve_schedule(db: Session, employee, occurred_at_utc):
    assignments = (
        db.query(EmployeeSchedule, WorkSchedule)
        .join(
            WorkSchedule,
            WorkSchedule.id == EmployeeSchedule.schedule_id,
        )
        .filter(
            EmployeeSchedule.employee_id == employee.id,
            WorkSchedule.is_active.is_(True),
        )
        .order_by(EmployeeSchedule.effective_from.desc())
        .all()
    )

    for assignment, schedule in assignments:
        zone = ZoneInfo(schedule.timezone)
        local_date = occurred_at_utc.astimezone(zone).date()

        if assignment.effective_from > local_date:
            continue

        if (
            assignment.effective_to is not None
            and assignment.effective_to < local_date
        ):
            continue

        return assignment, schedule, zone, local_date

    raise AttendanceServiceError(
        "No active work schedule was found for this employee."
    )


def _get_day_events(db, employee_id, local_date, zone):
    start = datetime.combine(
        local_date, time.min, tzinfo=zone
    ).astimezone(timezone.utc)

    end = datetime.combine(
        local_date + timedelta(days=1),
        time.min,
        tzinfo=zone,
    ).astimezone(timezone.utc)

    return (
        db.query(AttendanceEvent)
        .filter(
            AttendanceEvent.employee_id == employee_id,
            AttendanceEvent.occurred_at_utc >= start,
            AttendanceEvent.occurred_at_utc < end,
        )
        .order_by(AttendanceEvent.occurred_at_utc.asc())
        .all()
    )


def _refresh_daily_summary(
    db,
    employee_id,
    schedule,
    local_date,
    events,
):
    accepted = [
        event for event in events
        if event.decision_status == "accepted"
    ]

    review_required = any(
        event.decision_status == "needs_review"
        for event in events
    )

    check_ins = [
        event for event in accepted
        if event.event_type == "check_in"
    ]

    check_outs = [
        event for event in accepted
        if event.event_type == "check_out"
    ]

    day = (
        db.query(AttendanceDay)
        .filter(
            AttendanceDay.employee_id == employee_id,
            AttendanceDay.work_date == local_date,
        )
        .first()
    )

    if not accepted and not review_required:
        return

    if day is None:
        day = AttendanceDay(
            employee_id=employee_id,
            schedule_id=schedule.id,
            work_date=local_date,
        )
        db.add(day)

    day.schedule_id = schedule.id

    if review_required:
        day.status = "needs_review"
        day.review_note = "One or more attendance events need review."
        return

    first_check_in = (
        check_ins[0].occurred_at_utc if check_ins else None
    )

    last_check_out = (
        check_outs[-1].occurred_at_utc if check_outs else None
    )

    result = evaluate_day(
        work_date=local_date,
        schedule_timezone=schedule.timezone,
        start_time=schedule.start_time,
        end_time=schedule.end_time,
        grace_minutes=schedule.grace_minutes,
        working_weekdays={
            row.weekday
            for row in db.query(ScheduleWorkday)
            .filter(ScheduleWorkday.schedule_id == schedule.id)
            .all()
        },
        check_in_utc=first_check_in,
        check_out_utc=last_check_out,
        finalizing=False,
    )

    day.first_check_in_utc = first_check_in
    day.last_check_out_utc = last_check_out
    day.status = result["status"]
    day.minutes_late = result["minutes_late"]
    day.minutes_early_departure = result["minutes_early_departure"]
    day.worked_minutes = result["worked_minutes"]
    day.review_note = result["review_note"]


def record_attendance_event(
    db: Session,
    *,
    employee_code: str,
    event_type: str,
    occurred_at_utc: datetime,
    confidence: float,
    camera_id: str | None = None,
    decision_status: str = "needs_review",
):
    if event_type not in ("check_in", "check_out"):
        raise AttendanceServiceError("Invalid event type.")

    if (
        occurred_at_utc.tzinfo is None
        or occurred_at_utc.utcoffset() is None
    ):
        raise AttendanceServiceError(
            "Event timestamp must include a timezone."
        )

    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise AttendanceServiceError("Invalid confidence value.")

    if decision_status not in ("accepted", "needs_review"):
        raise AttendanceServiceError("Invalid decision status.")

    if camera_id is not None and len(camera_id) > 60:
        raise AttendanceServiceError("Camera ID is too long.")

    timestamp = occurred_at_utc.astimezone(timezone.utc)

    employee = (
        db.query(Employee)
        .filter(
            Employee.employee_code == employee_code,
            Employee.is_active.is_(True),
        )
        .first()
    )

    if employee is None:
        raise AttendanceServiceError("Active employee not found.")

    assignment, schedule, zone, local_date = _resolve_schedule(
        db, employee, timestamp
    )

    is_working_day = (
        db.query(ScheduleWorkday)
        .filter(
            ScheduleWorkday.schedule_id == schedule.id,
            ScheduleWorkday.weekday == local_date.weekday(),
        )
        .first()
    )

    if is_working_day is None:
        raise AttendanceServiceError(
            "This employee is not scheduled to work today."
        )

    events = _get_day_events(
        db, employee.id, local_date, zone
    )

    same_type = [
        event for event in events
        if event.event_type == event_type
    ]

    if same_type:
        previous = same_type[-1]

        difference = (
            timestamp - previous.occurred_at_utc
        ).total_seconds()

        if 0 <= difference <= DUPLICATE_WINDOW_SECONDS:
            return previous, True

        raise AttendanceServiceError(
            f"A {event_type} event already exists for this workday."
        )

    if event_type == "check_in":
        if any(event.event_type == "check_out" for event in events):
            raise AttendanceServiceError(
                "Cannot check in after a checkout event."
            )

    else:
        check_ins = [
            event for event in events
            if event.event_type == "check_in"
        ]

        if not check_ins:
            raise AttendanceServiceError(
                "Checkout requires a previous check-in."
            )

        if timestamp <= check_ins[-1].occurred_at_utc:
            raise AttendanceServiceError(
                "Checkout must occur after check-in."
            )

    review_note = None

    if decision_status == "needs_review":
        review_note = "Pending biometric and event validation."

    event = AttendanceEvent(
        employee_id=employee.id,
        event_type=event_type,
        occurred_at_utc=timestamp,
        confidence=confidence,
        camera_id=camera_id,
        decision_status=decision_status,
        review_note=review_note,
    )

    db.add(event)
    db.flush()

    events.append(event)

    _refresh_daily_summary(
        db,
        employee.id,
        schedule,
        local_date,
        events,
    )

    db.commit()

    return event, False