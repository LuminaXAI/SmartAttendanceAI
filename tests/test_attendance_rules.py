from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

import pytest

from src.attendance_rules import evaluate_day


WORK_DATE = date(2026, 12, 8)
ZONE = ZoneInfo("Asia/Aden")
WORKING_DAYS = {0, 1, 2, 3, 6}


def local_time(hour, minute):
    return datetime.combine(
        WORK_DATE,
        time(hour, minute),
        tzinfo=ZONE,
    ).astimezone(timezone.utc)


def evaluate(check_in=None, check_out=None, finalizing=False):
    return evaluate_day(
        work_date=WORK_DATE,
        schedule_timezone="Asia/Aden",
        start_time=time(8, 0),
        end_time=time(16, 0),
        grace_minutes=10,
        working_weekdays=WORKING_DAYS,
        check_in_utc=check_in,
        check_out_utc=check_out,
        finalizing=finalizing,
    )


def test_early_arrival_is_present():
    assert evaluate(local_time(7, 55))["status"] == "pending"


def test_arrival_within_grace_is_not_late():
    result = evaluate(
        local_time(8, 10),
        local_time(16, 0),
    )
    assert result["status"] == "present"
    assert result["minutes_late"] == 0


def test_arrival_after_grace_is_late():
    result = evaluate(
        local_time(8, 11),
        local_time(16, 0),
    )
    assert result["status"] == "late"
    assert result["minutes_late"] == 11


def test_no_checkin_before_finalization_is_pending():
    assert evaluate()["status"] == "pending"


def test_no_checkin_after_finalization_is_absent():
    assert evaluate(finalizing=True)["status"] == "absent"


def test_missing_checkout_after_finalization_is_incomplete():
    result = evaluate(local_time(8, 0), finalizing=True)
    assert result["status"] == "incomplete"


def test_early_departure_is_calculated():
    result = evaluate(
        local_time(8, 0),
        local_time(15, 30),
    )
    assert result["status"] == "present"
    assert result["minutes_early_departure"] == 30
    assert result["worked_minutes"] == 450


def test_nonworking_day_is_rejected():
    with pytest.raises(ValueError):
        evaluate_day(
            work_date=date(2026, 12, 12),
            schedule_timezone="Asia/Aden",
            start_time=time(8, 0),
            end_time=time(16, 0),
            grace_minutes=10,
            working_weekdays=WORKING_DAYS,
        )