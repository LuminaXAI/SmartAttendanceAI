from datetime import date

import pytest
from sqlalchemy import create_engine, inspect, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.database import Base, Employee, _register_all_models
from src.workforce_models import Company, Branch, Department, EmployeeProfile
from src.leave_models import LeaveType, LeaveRequest
from src.payroll_models import PayrollPeriod, SalaryComponent


@pytest.fixture()
def schema_engine():
    _register_all_models()
    test_engine = create_engine("sqlite+pysqlite:///:memory:")

    @event.listens_for(test_engine, "connect")
    def _fk_on(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(test_engine)
    yield test_engine
    Base.metadata.drop_all(test_engine)
    test_engine.dispose()


def test_full_hr_database_schema_is_registered(schema_engine):
    names = set(inspect(schema_engine).get_table_names())
    expected = {
        "employees", "face_templates", "attendance_events", "admin_users",
        "auth_sessions", "work_schedules", "schedule_workdays",
        "employee_schedules", "attendance_days", "attendance_closure_logs",
        "admin_audit_logs", "schema_migrations", "companies", "branches",
        "departments", "employee_profiles", "attendance_devices", "leave_types",
        "leave_balances", "leave_requests", "company_holidays", "overtime_requests",
        "attendance_correction_requests", "payroll_periods", "salary_components",
        "employee_salaries", "payroll_records", "payroll_items",
    }
    assert expected.issubset(names)


def test_hr_records_link_to_existing_employee_schema(schema_engine):
    with Session(schema_engine) as db:
        company = Company(code="ACME", name="Acme Demo", timezone="Asia/Aden")
        db.add(company)
        db.flush()
        branch = Branch(company_id=company.id, code="SANA", name="Sanaa")
        department = Department(company_id=company.id, code="OPS", name="Operations")
        employee = Employee(employee_code="EMP-DB-1", full_name="Demo Employee")
        db.add_all([branch, department, employee])
        db.flush()
        profile = EmployeeProfile(
            employee_id=employee.id,
            company_id=company.id,
            branch_id=branch.id,
            department_id=department.id,
        )
        leave_type = LeaveType(company_id=company.id, code="ANNUAL", name="Annual", annual_quota_days=30)
        db.add_all([profile, leave_type])
        db.flush()
        request = LeaveRequest(
            employee_id=employee.id,
            leave_type_id=leave_type.id,
            start_date=date(2026, 12, 21),
            end_date=date(2026, 12, 22),
            requested_days=2,
            reason="Synthetic test",
        )
        db.add(request)
        db.commit()
        assert db.get(EmployeeProfile, employee.id).company_id == company.id
        assert request.status == "pending"


def test_duplicate_payroll_period_is_rejected(schema_engine):
    with Session(schema_engine) as db:
        company = Company(code="PAY", name="Payroll Demo")
        db.add(company)
        db.flush()
        period = PayrollPeriod(
            company_id=company.id, period_year=2026, period_month=12,
            start_date=date(2026, 12, 1), end_date=date(2026, 12, 31),
        )
        db.add(period)
        db.commit()
        db.add(PayrollPeriod(
            company_id=company.id, period_year=2026, period_month=12,
            start_date=date(2026, 12, 1), end_date=date(2026, 12, 31),
        ))
        with pytest.raises(IntegrityError):
            db.commit()
