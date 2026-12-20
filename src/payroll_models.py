"""Payroll schema. Amounts use fixed-point Numeric, never binary Float."""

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


class PayrollPeriod(Base):
    __tablename__ = "payroll_periods"
    __table_args__ = (
        UniqueConstraint("company_id", "period_year", "period_month", name="uq_payroll_company_period"),
        CheckConstraint("period_month >= 1 AND period_month <= 12", name="ck_payroll_period_month"),
        CheckConstraint("end_date >= start_date", name="ck_payroll_period_dates"),
        CheckConstraint(
            "status IN ('draft','calculated','approved','paid','closed')",
            name="ck_payroll_period_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(
        ForeignKey("companies.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    period_year: Mapped[int] = mapped_column(Integer, nullable=False)
    period_month: Mapped[int] = mapped_column(Integer, nullable=False)
    start_date: Mapped[object] = mapped_column(Date, nullable=False)
    end_date: Mapped[object] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="draft", nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    closed_at_utc: Mapped[datetime | None] = mapped_column(UTCDateTime())


class SalaryComponent(Base):
    __tablename__ = "salary_components"
    __table_args__ = (
        UniqueConstraint("company_id", "code", name="uq_salary_component_company_code"),
        CheckConstraint("component_type IN ('earning','deduction')", name="ck_salary_component_type"),
        CheckConstraint("calculation_method IN ('fixed','percentage')", name="ck_salary_component_method"),
        CheckConstraint("default_amount >= 0", name="ck_salary_component_amount"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(
        ForeignKey("companies.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    code: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    component_type: Mapped[str] = mapped_column(String(20), nullable=False)
    calculation_method: Mapped[str] = mapped_column(String(20), default="fixed", nullable=False)
    default_amount: Mapped[float] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    is_taxable: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class EmployeeSalary(Base):
    __tablename__ = "employee_salaries"
    __table_args__ = (
        CheckConstraint("base_salary >= 0", name="ck_employee_salary_nonnegative"),
        CheckConstraint("pay_frequency IN ('monthly','weekly','daily')", name="ck_employee_salary_frequency"),
        CheckConstraint(
            "effective_to IS NULL OR effective_to >= effective_from",
            name="ck_employee_salary_dates",
        ),
        Index("ix_employee_salary_effective", "employee_id", "effective_from", "effective_to"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    base_salary: Mapped[float] = mapped_column(Numeric(14, 2), nullable=False)
    currency_code: Mapped[str] = mapped_column(String(3), default="YER", nullable=False)
    pay_frequency: Mapped[str] = mapped_column(String(20), default="monthly", nullable=False)
    effective_from: Mapped[object] = mapped_column(Date, nullable=False)
    effective_to: Mapped[object | None] = mapped_column(Date)
    created_by_admin_id: Mapped[int | None] = mapped_column(
        ForeignKey("admin_users.id", ondelete="SET NULL")
    )
    created_at_utc: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class PayrollRecord(Base):
    __tablename__ = "payroll_records"
    __table_args__ = (
        UniqueConstraint("payroll_period_id", "employee_id", name="uq_payroll_employee_period"),
        CheckConstraint(
            "base_salary >= 0 AND overtime_amount >= 0 AND allowance_total >= 0 "
            "AND deduction_total >= 0 AND gross_pay >= 0 AND net_pay >= 0",
            name="ck_payroll_amounts_nonnegative",
        ),
        CheckConstraint("status IN ('draft','approved','paid','void')", name="ck_payroll_record_status"),
        Index("ix_payroll_record_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    payroll_period_id: Mapped[int] = mapped_column(
        ForeignKey("payroll_periods.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    currency_code: Mapped[str] = mapped_column(String(3), default="YER", nullable=False)
    base_salary: Mapped[float] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    overtime_amount: Mapped[float] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    allowance_total: Mapped[float] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    deduction_total: Mapped[float] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    gross_pay: Mapped[float] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    net_pay: Mapped[float] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="draft", nullable=False)
    approved_by_admin_id: Mapped[int | None] = mapped_column(
        ForeignKey("admin_users.id", ondelete="SET NULL")
    )
    generated_at_utc: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    paid_at_utc: Mapped[datetime | None] = mapped_column(UTCDateTime())
    payment_reference: Mapped[str | None] = mapped_column(String(100))


class PayrollItem(Base):
    __tablename__ = "payroll_items"
    __table_args__ = (
        CheckConstraint("item_type IN ('earning','deduction')", name="ck_payroll_item_type"),
        CheckConstraint("quantity >= 0 AND rate >= 0 AND amount >= 0", name="ck_payroll_item_amounts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    payroll_record_id: Mapped[int] = mapped_column(
        ForeignKey("payroll_records.id", ondelete="CASCADE"), nullable=False, index=True
    )
    salary_component_id: Mapped[int | None] = mapped_column(
        ForeignKey("salary_components.id", ondelete="SET NULL")
    )
    item_type: Mapped[str] = mapped_column(String(20), nullable=False)
    description: Mapped[str] = mapped_column(String(160), nullable=False)
    quantity: Mapped[float] = mapped_column(Numeric(12, 2), default=1, nullable=False)
    rate: Mapped[float] = mapped_column(Numeric(14, 2), default=0, nullable=False)
    amount: Mapped[float] = mapped_column(Numeric(14, 2), nullable=False)
