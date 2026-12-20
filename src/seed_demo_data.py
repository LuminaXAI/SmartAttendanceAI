"""Insert synthetic organization data for demonstrations (never production data)."""

from src.database import SessionLocal, init_db
from src.leave_models import LeaveType
from src.workforce_models import Branch, Company, Department, EmployeeProfile
from src.database import Employee
from src.payroll_models import SalaryComponent


def seed_demo_data() -> None:
    init_db()
    with SessionLocal.begin() as db:
        company = db.query(Company).filter_by(code="DEMO-ORG").one_or_none()
        if company is None:
            company = Company(
                code="DEMO-ORG",
                name="شركة تجريبية - SmartAttendanceAI",
                legal_name="Demo Organization",
                currency_code="YER",
                timezone="Asia/Aden",
            )
            db.add(company)
            db.flush()

        branch = db.query(Branch).filter_by(
            company_id=company.id, code="DEMO-HQ"
        ).one_or_none()
        if branch is None:
            branch = Branch(
                company_id=company.id,
                code="DEMO-HQ",
                name="الفرع الرئيسي التجريبي",
                timezone="Asia/Aden",
            )
            db.add(branch)
            db.flush()

        department = db.query(Department).filter_by(
            company_id=company.id, code="DEMO-OPS"
        ).one_or_none()
        if department is None:
            department = Department(
                company_id=company.id,
                branch_id=branch.id,
                code="DEMO-OPS",
                name="قسم العمليات التجريبي",
            )
            db.add(department)
            db.flush()

        employee = db.query(Employee).filter_by(employee_code="DEMO-001").one_or_none()
        if employee is None:
            employee = Employee(
                employee_code="DEMO-001",
                full_name="موظف تجريبي",
                department="قسم العمليات التجريبي",
                is_active=True,
            )
            db.add(employee)
            db.flush()

        profile = db.get(EmployeeProfile, employee.id)
        if profile is None:
            db.add(EmployeeProfile(
                employee_id=employee.id,
                company_id=company.id,
                branch_id=branch.id,
                department_id=department.id,
                job_title="موظف تجريبي",
                employment_type="full_time",
            ))

        for code, name, quota, paid in (
            ("ANNUAL", "إجازة سنوية تجريبية", 30, True),
            ("SICK", "إجازة مرضية تجريبية", 10, True),
            ("UNPAID", "إجازة بدون راتب تجريبية", 0, False),
        ):
            exists = db.query(LeaveType).filter_by(
                company_id=company.id, code=code
            ).one_or_none()
            if exists is None:
                db.add(LeaveType(
                    company_id=company.id,
                    code=code,
                    name=name,
                    annual_quota_days=quota,
                    is_paid=paid,
                ))

        for code, name, kind in (
            ("BASE", "الراتب الأساسي", "earning"),
            ("TRANSPORT", "بدل النقل", "earning"),
            ("OVERTIME", "العمل الإضافي", "earning"),
            ("DEDUCTION", "استقطاع تجريبي", "deduction"),
        ):
            exists = db.query(SalaryComponent).filter_by(
                company_id=company.id, code=code
            ).one_or_none()
            if exists is None:
                db.add(SalaryComponent(
                    company_id=company.id,
                    code=code,
                    name=name,
                    component_type=kind,
                    calculation_method="fixed",
                    default_amount=0,
                    is_taxable=False,
                ))

    print("Synthetic demo organization data is ready.")
    print("Demo employee code: DEMO-001")
    print("No face templates, real employee data, or admin accounts were created.")


if __name__ == "__main__":
    seed_demo_data()
