"""Leave, holiday and attendance-correction persistence models."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base, UTCDateTime


class LeaveType(Base):
    __tablename__ = "leave_types"
    __table_args__ = (
        UniqueConstraint("company_id", "code", name="uq_leave_type_company_code"),
        CheckConstraint("annual_quota_days >= 0", name="ck_leave_type_quota"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(
        ForeignKey("companies.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    code: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    annual_quota_days: Mapped[float] = mapped_column(Numeric(7, 2), default=0, nullable=False)
    is_paid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    requires_approval: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class LeaveBalance(Base):
    __tablename__ = "leave_balances"
    __table_args__ = (
        UniqueConstraint("employee_id", "leave_type_id", "leave_year", name="uq_leave_balance_year"),
        CheckConstraint(
            "entitled_days >= 0 AND carryover_days >= 0 AND used_days >= 0 AND reserved_days >= 0",
            name="ck_leave_balance_nonnegative",
        ),
        Index("ix_leave_balance_year", "leave_year"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    leave_type_id: Mapped[int] = mapped_column(
        ForeignKey("leave_types.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    leave_year: Mapped[int] = mapped_column(Integer, nullable=False)
    entitled_days: Mapped[float] = mapped_column(Numeric(7, 2), default=0, nullable=False)
    carryover_days: Mapped[float] = mapped_column(Numeric(7, 2), default=0, nullable=False)
    used_days: Mapped[float] = mapped_column(Numeric(7, 2), default=0, nullable=False)
    reserved_days: Mapped[float] = mapped_column(Numeric(7, 2), default=0, nullable=False)


class LeaveRequest(Base):
    __tablename__ = "leave_requests"
    __table_args__ = (
        CheckConstraint("end_date >= start_date", name="ck_leave_request_dates"),
        CheckConstraint("requested_days > 0", name="ck_leave_request_days"),
        CheckConstraint(
            "status IN ('pending','approved','rejected','cancelled')",
            name="ck_leave_request_status",
        ),
        Index("ix_leave_request_employee_dates", "employee_id", "start_date", "end_date"),
        Index("ix_leave_request_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    leave_type_id: Mapped[int] = mapped_column(
        ForeignKey("leave_types.id", ondelete="RESTRICT"), nullable=False
    )
    start_date: Mapped[object] = mapped_column(Date, nullable=False)
    end_date: Mapped[object] = mapped_column(Date, nullable=False)
    requested_days: Mapped[float] = mapped_column(Numeric(7, 2), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(1000))
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    submitted_at_utc: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    reviewed_by_admin_id: Mapped[int | None] = mapped_column(
        ForeignKey("admin_users.id", ondelete="SET NULL")
    )
    reviewed_at_utc: Mapped[datetime | None] = mapped_column(UTCDateTime())
    reviewer_note: Mapped[str | None] = mapped_column(String(1000))


class CompanyHoliday(Base):
    __tablename__ = "company_holidays"
    __table_args__ = (
        CheckConstraint("holiday_type IN ('public','company','branch')", name="ck_holiday_type"),
        Index("ix_company_holiday_date", "company_id", "holiday_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(
        ForeignKey("companies.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    branch_id: Mapped[int | None] = mapped_column(
        ForeignKey("branches.id", ondelete="CASCADE")
    )
    holiday_date: Mapped[object] = mapped_column(Date, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    holiday_type: Mapped[str] = mapped_column(String(20), default="company", nullable=False)
    is_paid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class OvertimeRequest(Base):
    __tablename__ = "overtime_requests"
    __table_args__ = (
        CheckConstraint("requested_minutes > 0", name="ck_overtime_requested_minutes"),
        CheckConstraint("approved_minutes >= 0", name="ck_overtime_approved_minutes"),
        CheckConstraint(
            "status IN ('pending','approved','rejected','cancelled')",
            name="ck_overtime_status",
        ),
        Index("ix_overtime_employee_date", "employee_id", "work_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    work_date: Mapped[object] = mapped_column(Date, nullable=False)
    requested_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    approved_minutes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reason: Mapped[str | None] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    reviewed_by_admin_id: Mapped[int | None] = mapped_column(
        ForeignKey("admin_users.id", ondelete="SET NULL")
    )
    reviewed_at_utc: Mapped[datetime | None] = mapped_column(UTCDateTime())


class AttendanceCorrectionRequest(Base):
    __tablename__ = "attendance_correction_requests"
    __table_args__ = (
        CheckConstraint("requested_event_type IN ('check_in','check_out')", name="ck_correction_event_type"),
        CheckConstraint(
            "status IN ('pending','approved','rejected','cancelled')",
            name="ck_correction_status",
        ),
        Index("ix_correction_employee_date", "employee_id", "work_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    attendance_event_id: Mapped[int | None] = mapped_column(
        ForeignKey("attendance_events.id", ondelete="SET NULL")
    )
    work_date: Mapped[object] = mapped_column(Date, nullable=False)
    requested_event_type: Mapped[str] = mapped_column(String(10), nullable=False)
    requested_at_utc: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    reason: Mapped[str] = mapped_column(String(1000), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    reviewed_by_admin_id: Mapped[int | None] = mapped_column(
        ForeignKey("admin_users.id", ondelete="SET NULL")
    )
    reviewed_at_utc: Mapped[datetime | None] = mapped_column(UTCDateTime())
    reviewer_note: Mapped[str | None] = mapped_column(String(1000))
