import math
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo


def _to_local(value: datetime, zone: ZoneInfo) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamps must be timezone-aware.")

    return value.astimezone(zone)


def evaluate_day(
    *,
    work_date: date,
    schedule_timezone: str,
    start_time: time,
    end_time: time,
    grace_minutes: int,
    working_weekdays: set[int],
    check_in_utc: datetime | None = None,
    check_out_utc: datetime | None = None,
    finalizing: bool = False,
) -> dict:
    """
    Evaluate one employee's attendance day.

    This function calculates results only.
    It does not write to the database.
    """

    zone = ZoneInfo(schedule_timezone)

    if work_date.weekday() not in working_weekdays:
        raise ValueError("The selected date is not a working day.")

    if end_time <= start_time:
        raise ValueError("Overnight schedules are not supported.")

    if not 0 <= grace_minutes <= 180:
        raise ValueError("Invalid grace period.")

    scheduled_start = datetime.combine(
        work_date, start_time, tzinfo=zone
    )

    scheduled_end = datetime.combine(
        work_date, end_time, tzinfo=zone
    )

    result = {
        "status": "pending",
        "minutes_late": 0,
        "minutes_early_departure": 0,
        "worked_minutes": 0,
        "review_note": None,
    }

    if check_in_utc is None:
        if check_out_utc is not None:
            raise ValueError("Checkout cannot exist without check-in.")

        result["status"] = "absent" if finalizing else "pending"
        return result

    check_in = _to_local(check_in_utc, zone)

    if check_in.date() != work_date:
        raise ValueError("Check-in belongs to a different work date.")

    if check_out_utc is not None:
        check_out = _to_local(check_out_utc, zone)

        if check_out.date() != work_date:
            raise ValueError("Overnight checkout is not supported.")

        if check_out < check_in:
            raise ValueError("Checkout cannot precede check-in.")
    else:
        check_out = None

    if check_in > scheduled_end:
        result["status"] = "needs_review"
        result["review_note"] = (
            "First arrival occurred after scheduled end time."
        )

    late_threshold = (
        scheduled_start.timestamp() + grace_minutes * 60
    )

    if check_in.timestamp() > late_threshold:
        result["minutes_late"] = math.ceil(
            (check_in - scheduled_start).total_seconds() / 60
        )

        if result["status"] != "needs_review":
            result["status"] = "late"

    if check_out is None:
        if finalizing and result["status"] != "needs_review":
            result["status"] = "incomplete"
        elif not finalizing and result["status"] != "needs_review":
            result["status"] = "pending"

        return result

    if check_out < scheduled_end:
        result["minutes_early_departure"] = math.ceil(
            (scheduled_end - check_out).total_seconds() / 60
        )

    result["worked_minutes"] = int(
        (check_out - check_in).total_seconds() // 60
    )

    if result["status"] == "pending":
        result["status"] = "present"

    return result