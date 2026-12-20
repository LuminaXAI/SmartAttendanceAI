from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    Float,
    ForeignKey,
    Integer,
    String,
    Time,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base, UTCDateTime, init_db


class WorkSchedule(Base):
    __tablename__ = "work_schedules"

    __table_args__ = (
        CheckConstraint(
            "grace_minutes >= 0 AND grace_minutes <= 180",
            name="ck_schedule_grace",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    timezone: Mapped[str] = mapped_column(
        String(80), nullable=False
    )
    start_time: Mapped[object] = mapped_column(Time, nullable=False)
    end_time: Mapped[object] = mapped_column(Time, nullable=False)
    grace_minutes: Mapped[int] = mapped_column(
        Integer, default=10, nullable=False
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )


class ScheduleWorkday(Base):
    __tablename__ = "schedule_workdays"

    __table_args__ = (
        CheckConstraint(
            "weekday >= 0 AND weekday <= 6",
            name="ck_schedule_weekday",
        ),
        UniqueConstraint(
            "schedule_id",
            "weekday",
            name="uq_schedule_weekday",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    schedule_id: Mapped[int] = mapped_column(
        ForeignKey("work_schedules.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    weekday: Mapped[int] = mapped_column(Integer, nullable=False)


class EmployeeSchedule(Base):
    __tablename__ = "employee_schedules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    schedule_id: Mapped[int] = mapped_column(
        ForeignKey("work_schedules.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    effective_from: Mapped[object] = mapped_column(
        Date, nullable=False
    )
    effective_to: Mapped[object | None] = mapped_column(Date)


class AttendanceDay(Base):
    __tablename__ = "attendance_days"

    __table_args__ = (
        UniqueConstraint(
            "employee_id",
            "work_date",
            name="uq_employee_work_date",
        ),
        CheckConstraint(
            "status IN ('pending', 'present', 'late', "
            "'absent', 'incomplete', 'needs_review')",
            name="ck_attendance_day_status",
        ),
        CheckConstraint(
            "minutes_late >= 0 AND minutes_early_departure >= 0 "
            "AND worked_minutes >= 0",
            name="ck_attendance_day_minutes",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    schedule_id: Mapped[int] = mapped_column(
        ForeignKey("work_schedules.id", ondelete="RESTRICT"),
        nullable=False,
    )
    work_date: Mapped[object] = mapped_column(Date, nullable=False)

    first_check_in_utc: Mapped[object | None] = mapped_column(
        UTCDateTime()
    )
    last_check_out_utc: Mapped[object | None] = mapped_column(
        UTCDateTime()
    )

    status: Mapped[str] = mapped_column(
        String(20), default="pending", nullable=False
    )

    minutes_late: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )
    minutes_early_departure: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )
    worked_minutes: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    review_note: Mapped[str | None] = mapped_column(String(300))


if __name__ == "__main__":
    init_db()

    print("Attendance scheduling schema initialized.")

    for table in (
        "work_schedules",
        "schedule_workdays",
        "employee_schedules",
        "attendance_days",
    ):
        print(f"[OK] {table}")