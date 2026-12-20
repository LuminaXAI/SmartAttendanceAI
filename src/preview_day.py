from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from src.database import SessionLocal, Employee, AttendanceEvent
from src.scheduling import (
    WorkSchedule,
    ScheduleWorkday,
    EmployeeSchedule,
)
from src.attendance_rules import evaluate_day


STATUS_LABELS = {
    "absent": "غائب",
    "incomplete": "سجل غير مكتمل",
    "present": "حاضر",
    "late": "متأخر",
    "needs_review": "يحتاج مراجعة",
    "pending": "قيد الانتظار",
    "not_due": "لم ينته الدوام",
}


def preview_day(work_date, now_utc):
    results = []

    with SessionLocal() as db:
        employees = (
            db.query(Employee)
            .filter(Employee.is_active.is_(True))
            .all()
        )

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
                    EmployeeSchedule.effective_from <= work_date,
                )
                .order_by(EmployeeSchedule.effective_from.desc())
                .all()
            )

            selected = None

            for assignment, schedule in assignments:
                if (
                    assignment.effective_to is not None
                    and assignment.effective_to < work_date
                ):
                    continue

                selected = (assignment, schedule)
                break

            if selected is None:
                continue

            assignment, schedule = selected
            zone = ZoneInfo(schedule.timezone)

            weekdays = {
                row.weekday
                for row in db.query(ScheduleWorkday)
                .filter(
                    ScheduleWorkday.schedule_id == schedule.id
                )
                .all()
            }

            if work_date.weekday() not in weekdays:
                continue

            shift_end = datetime.combine(
                work_date,
                schedule.end_time,
                tzinfo=zone,
            )

            if now_utc.astimezone(zone) < shift_end:
                results.append({
                    "employee": employee,
                    "schedule": schedule,
                    "status": "not_due",
                    "check_in": None,
                    "check_out": None,
                    "minutes_late": 0,
                    "note": "The scheduled shift has not ended.",
                })
                continue

            day_start = datetime.combine(
                work_date,
                time.min,
                tzinfo=zone,
            ).astimezone(timezone.utc)

            day_end = datetime.combine(
                work_date + timedelta(days=1),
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
                .order_by(AttendanceEvent.occurred_at_utc.asc())
                .all()
            )

            accepted = [
                event for event in events
                if event.decision_status == "accepted"
            ]

            check_ins = [
                event for event in accepted
                if event.event_type == "check_in"
            ]

            check_outs = [
                event for event in accepted
                if event.event_type == "check_out"
            ]

            review_required = any(
                event.decision_status == "needs_review"
                for event in events
            )

            first_check_in = (
                check_ins[0].occurred_at_utc if check_ins else None
            )

            last_check_out = (
                check_outs[-1].occurred_at_utc if check_outs else None
            )

            if review_required or (check_outs and not check_ins):
                status = "needs_review"
                minutes_late = 0
                note = "Events require manual review."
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
                minutes_late = result["minutes_late"]
                note = result["review_note"]

            results.append({
                "employee": employee,
                "schedule": schedule,
                "status": status,
                "check_in": first_check_in,
                "check_out": last_check_out,
                "minutes_late": minutes_late,
                "note": note,
            })

    return results


def main():
    zone = ZoneInfo("Asia/Aden")
    today = datetime.now(zone).date()

    print("\n========== DAILY CLOSURE PREVIEW ==========\n")
    print("This operation is READ-ONLY. No records will be changed.\n")

    raw_date = input(
        f"Work date (YYYY-MM-DD) [{today.isoformat()}]: "
    ).strip()

    work_date = date.fromisoformat(raw_date) if raw_date else today

    if work_date > today:
        raise ValueError("Future work dates cannot be finalized.")

    results = preview_day(
        work_date,
        datetime.now(timezone.utc),
    )

    print(f"\nPreview date: {work_date}")
    print("-" * 75)

    if not results:
        print("No active scheduled employees found for this date.")
        return

    counts = {}

    for item in results:
        employee = item["employee"]
        schedule = item["schedule"]
        status = item["status"]

        counts[status] = counts.get(status, 0) + 1

        check_in = (
            item["check_in"].astimezone(
                ZoneInfo(schedule.timezone)
            ).strftime("%H:%M")
            if item["check_in"] else "—"
        )

        check_out = (
            item["check_out"].astimezone(
                ZoneInfo(schedule.timezone)
            ).strftime("%H:%M")
            if item["check_out"] else "—"
        )

        print(f"Employee: {employee.full_name}")
        print(f"Code: {employee.employee_code}")
        print(f"Schedule: {schedule.name}")
        print(f"Expected hours: {schedule.start_time} - {schedule.end_time}")
        print(f"Check-in: {check_in}")
        print(f"Check-out: {check_out}")
        print(f"Late minutes: {item['minutes_late']}")
        print(f"Projected result: {STATUS_LABELS[status]}")

        if item["note"]:
            print(f"Note: {item['note']}")

        print("-" * 75)

    print("\n========== SUMMARY ==========")

    for status, count in counts.items():
        print(f"{STATUS_LABELS[status]}: {count}")

    print("\nPREVIEW ONLY: No attendance records were created or modified.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPreview cancelled.")
    except Exception as exc:
        print(f"\nPreview failed: {exc}")