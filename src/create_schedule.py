from datetime import date, datetime, time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import or_

from src.database import SessionLocal, Employee
from src.scheduling import (
    WorkSchedule,
    ScheduleWorkday,
    EmployeeSchedule,
)


WEEKDAYS = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday",
}


def ask(prompt, default):
    value = input(f"{prompt} [{default}]: ").strip()
    return value or default


def create_schedule():
    print("\n========== CREATE WORK SCHEDULE ==========\n")

    employee_code = ask("Employee code", "TEST-001")
    name = ask("Schedule name", "دوام الشركة الأساسي")
    timezone_name = ask("Company timezone", "Asia/Aden")

    try:
        zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        raise ValueError("Invalid timezone. Example: Asia/Aden")

    start_text = ask("Work start time (HH:MM)", "08:00")
    end_text = ask("Work end time (HH:MM)", "16:00")

    try:
        start_time = time.fromisoformat(start_text)
        end_time = time.fromisoformat(end_text)
    except ValueError:
        raise ValueError("Time must use HH:MM format.")

    if end_time <= start_time:
        raise ValueError(
            "End time must be later than start time. "
            "Overnight shifts are not supported yet."
        )

    grace_minutes = int(ask("Late grace minutes", "10"))

    if not 0 <= grace_minutes <= 180:
        raise ValueError("Grace period must be between 0 and 180.")

    print("\nWeekday numbers:")
    for number, day_name in WEEKDAYS.items():
        print(f"{number} = {day_name}")

    days_text = ask(
        "Working days, comma separated",
        "6,0,1,2,3",
    )

    try:
        weekdays = sorted(
            set(int(x.strip()) for x in days_text.split(","))
        )
    except ValueError:
        raise ValueError("Working days must be comma-separated numbers.")

    if not weekdays or any(day not in WEEKDAYS for day in weekdays):
        raise ValueError("Select at least one valid weekday from 0 to 6.")

    default_date = datetime.now(zone).date().isoformat()
    effective_text = ask("Effective date (YYYY-MM-DD)", default_date)

    try:
        effective_date = date.fromisoformat(effective_text)
    except ValueError:
        raise ValueError("Effective date must use YYYY-MM-DD.")

    with SessionLocal() as db:
        employee = (
            db.query(Employee)
            .filter(
                Employee.employee_code == employee_code,
                Employee.is_active.is_(True),
            )
            .first()
        )

        if employee is None:
            raise ValueError("Active employee was not found.")

        existing_assignment = (
            db.query(EmployeeSchedule)
            .filter(
                EmployeeSchedule.employee_id == employee.id,
                EmployeeSchedule.effective_from <= effective_date,
                or_(
                    EmployeeSchedule.effective_to.is_(None),
                    EmployeeSchedule.effective_to >= effective_date,
                ),
            )
            .first()
        )

        if existing_assignment:
            raise ValueError(
                "Employee already has a schedule effective on this date."
            )

        try:
            schedule = WorkSchedule(
                name=name,
                timezone=timezone_name,
                start_time=start_time,
                end_time=end_time,
                grace_minutes=grace_minutes,
                is_active=True,
            )

            db.add(schedule)
            db.flush()

            for weekday in weekdays:
                db.add(
                    ScheduleWorkday(
                        schedule_id=schedule.id,
                        weekday=weekday,
                    )
                )

            db.add(
                EmployeeSchedule(
                    employee_id=employee.id,
                    schedule_id=schedule.id,
                    effective_from=effective_date,
                    effective_to=None,
                )
            )

            db.commit()

            print("\n========== SCHEDULE CREATED ==========")
            print(f"Employee: {employee.full_name}")
            print(f"Employee code: {employee.employee_code}")
            print(f"Schedule ID: {schedule.id}")
            print(f"Schedule: {schedule.name}")
            print(f"Timezone: {zone.key}")
            print(f"Work hours: {start_time} - {end_time}")
            print(f"Grace period: {grace_minutes} minutes")
            print(
                "Working days: "
                + ", ".join(WEEKDAYS[d] for d in weekdays)
            )
            print(f"Effective from: {effective_date}")
            print("Assignment: SUCCESS")

        except Exception:
            db.rollback()
            raise


if __name__ == "__main__":
    try:
        create_schedule()
    except KeyboardInterrupt:
        print("\nSchedule creation cancelled.")
    except Exception as exc:
        print(f"\nSchedule creation failed: {exc}")