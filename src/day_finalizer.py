from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from src.database import Employee, AttendanceEvent
from src.scheduling import (
    WorkSchedule,
    ScheduleWorkday,
    EmployeeSchedule,
    AttendanceDay,
)
from src.attendance_rules import evaluate_day


def finalize_workday(
    db: Session,
    *,
    work_date: date,
    now_utc: datetime | None = None,
    commit: bool = True,
) -> dict:
    """
    Finalize attendance summaries for employees whose shifts have ended.
    Safe to run repeatedly: existing daily summaries are updated, not duplicated.
    """

    if now_utc is None:
        now_utc = datetime.now(timezone.utc)

    if now_utc.tzinfo is None or now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware.")

    now_utc = now_utc.astimezone(timezone.utc)

    stats = {
        "processed": 0,
        "created": 0,
        "absent": 0,
        "incomplete": 0,
        "present": 0,
        "late": 0,
        "needs_review": 0,
        "not_due": 0,
        "not_scheduled": 0,
        "no_schedule": 0,
    }

    employees = (
        db.query(Employee)
        .filter(Employee.is_active.is_(True))
        .all()
    )

    try:
        for employee in employees:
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
                .order_by(
                    EmployeeSchedule.effective_from.desc()
                )
                .all()
            )

            selected = None

            for assignment, schedule in assignments:
                if assignment.effective_from > work_date:
                    continue

                if (
                    assignment.effective_to is not None
                    and assignment.effective_to < work_date
                ):
                    continue

                selected = (assignment, schedule)
                break

            if selected is None:
                stats["no_schedule"] += 1
                continue

            assignment, schedule = selected
            zone = ZoneInfo(schedule.timezone)

            weekdays = {
                row.weekday
                for row in (
                    db.query(ScheduleWorkday)
                    .filter(
                        ScheduleWorkday.schedule_id == schedule.id
                    )
                    .all()
                )
            }

            if work_date.weekday() not in weekdays:
                stats["not_scheduled"] += 1
                continue

            scheduled_end = datetime.combine(
                work_date,
                schedule.end_time,
                tzinfo=zone,
            )

            now_local = now_utc.astimezone(zone)

            if now_local < scheduled_end:
                stats["not_due"] += 1
                continue

            day_start = datetime.combine(
                work_date,
                time.min,
                tzinfo=zone,
            ).astimezone(timezone.utc)

            day_end = datetime.combine(
                date.fromordinal(work_date.toordinal() + 1),
                time.min,
                tzinfo=zone,
            ).astimezone(timezone.utc)

            events = (
                db.query(AttendanceEvent)
                .filter(
                    AttendanceEvent.employee_id == employee.id,
                    AttendanceEvent.occurred_at_utc >= day_start,
                    AttendanceEvent.occurred_at_utc < day_end,
                )
                .order_by(
                    AttendanceEvent.occurred_at_utc.asc()
                )
                .all()
            )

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

            first_check_in = (
                check_ins[0].occurred_at_utc if check_ins else None
            )

            last_check_out = (
                check_outs[-1].occurred_at_utc if check_outs else None
            )

            result = None

            if review_required:
                status = "needs_review"
                review_note = (
                    "One or more attendance events require manual review."
                )

            elif check_outs and not check_ins:
                status = "needs_review"
                review_note = "Checkout exists without an accepted check-in."

            else:
                result = evaluate_day(
                    work_date=work_date,
                    schedule_timezone=schedule.timezone,
                    start_time=schedule.start_time,
                    end_time=schedule.end_time,
                    grace_minutes=schedule.grace_minutes,
                    working_weekdays=weekdays,
                    check_in_utc=first_check_in,
                    check_out_utc=last_check_out,
                    finalizing=True,
                )

                status = result["status"]
                review_note = result["review_note"]

            day = (
                db.query(AttendanceDay)
                .filter(
                    AttendanceDay.employee_id == employee.id,
                    AttendanceDay.work_date == work_date,
                )
                .first()
            )

            if day is None:
                day = AttendanceDay(
                    employee_id=employee.id,
                    schedule_id=schedule.id,
                    work_date=work_date,
                )
                db.add(day)
                stats["created"] += 1

            day.schedule_id = schedule.id
            day.first_check_in_utc = first_check_in
            day.last_check_out_utc = last_check_out
            day.status = status
            day.review_note = review_note

            if result is not None:
                day.minutes_late = result["minutes_late"]
                day.minutes_early_departure = (
                    result["minutes_early_departure"]
                )
                day.worked_minutes = result["worked_minutes"]

            else:
                day.minutes_late = 0
                day.minutes_early_departure = 0
                day.worked_minutes = 0

            stats["processed"] += 1
            stats[status] += 1

        if commit:
            db.commit()
        return stats

    except Exception:
        db.rollback()
        raise