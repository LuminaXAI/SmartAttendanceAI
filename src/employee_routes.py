import re

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.database import SessionLocal, Employee
from src.database import FaceTemplate
from src.admin_audit_model import AdminAuditLog


router = APIRouter(tags=["Employee Management"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class EmployeeCreate(BaseModel):
    employee_code: str = Field(min_length=1, max_length=32)
    full_name: str = Field(min_length=2, max_length=120)
    department: str | None = Field(default=None, max_length=100)


class EmployeeUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=120)
    department: str | None = Field(default=None, max_length=100)
    is_active: bool | None = None


def get_actor(request: Request):
    actor = getattr(request.state, "auth_user", None)

    if actor is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    return actor


def check_origin(request: Request):
    from urllib.parse import urlsplit

    origin = request.headers.get("origin")

    if not origin:
        raise HTTPException(
            status_code=403,
            detail="Origin header required.",
        )

    parsed = urlsplit(origin)

    if (
        parsed.scheme.lower() != request.url.scheme.lower()
        or parsed.netloc.lower() != request.url.netloc.lower()
    ):
        raise HTTPException(
            status_code=403,
            detail="Invalid request origin.",
        )


def audit_employee(
    db,
    actor,
    employee,
    action,
    details,
    ip_address,
):
    db.add(
        AdminAuditLog(
            actor_user_id=actor["id"],
            actor_username=actor["username"],
            actor_role=actor["role"],
            target_user_id=None,
            target_username=employee.employee_code,
            action=action,
            entity_type="employee",
            entity_id=str(employee.id),
            details=details,
            ip_address=ip_address,
            created_at_utc=datetime.now(timezone.utc),
        )
    )


@router.post("/api/employees", status_code=201)
def create_employee(
    body: EmployeeCreate,
    request: Request,
    db: Session = Depends(get_db),
):
    actor = get_actor(request)
    check_origin(request)

    employee_code = body.employee_code.strip().upper()
    full_name = body.full_name.strip()
    department = (
        body.department.strip()
        if body.department else None
    )

    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,31}", employee_code):
        raise HTTPException(
            status_code=422,
            detail="Employee code format is invalid.",
        )

    if not 2 <= len(full_name) <= 120:
        raise HTTPException(
            status_code=422,
            detail="Full name must contain 2-120 characters.",
        )

    if department == "":
        department = None

    if department and len(department) > 100:
        raise HTTPException(
            status_code=422,
            detail="Department is too long.",
        )

    existing = (
        db.query(Employee)
        .filter(Employee.employee_code == employee_code)
        .first()
    )

    if existing:
        raise HTTPException(
            status_code=409,
            detail="Employee code already exists.",
        )

    employee = Employee(
        employee_code=employee_code,
        full_name=full_name,
        department=department,
        is_active=True,
    )

    try:
        db.add(employee)
        db.flush()

        audit_employee(
            db,
            actor,
            employee,
            "employee_created",
            "Employee profile created.",
            request.client.host if request.client else None,
        )

        db.commit()
        db.refresh(employee)

        return {
            "id": employee.id,
            "employee_code": employee.employee_code,
            "full_name": employee.full_name,
            "department": employee.department,
            "is_active": employee.is_active,
            "face_enrolled": False,
        }

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Employee code already exists.",
        )


@router.patch("/api/employees/{employee_id}")
def update_employee(
    employee_id: int,
    body: EmployeeUpdate,
    request: Request,
    db: Session = Depends(get_db),
):
    actor = get_actor(request)
    check_origin(request)

    changes = body.model_dump(exclude_unset=True)

    if not changes:
        raise HTTPException(
            status_code=400,
            detail="No changes supplied.",
        )

    employee = db.get(Employee, employee_id)

    if employee is None:
        raise HTTPException(
            status_code=404,
            detail="Employee not found.",
        )

    details = []
    disabled_templates = 0

    try:
        if "full_name" in changes:
            value = changes["full_name"]

            if value is None or not 2 <= len(value.strip()) <= 120:
                raise HTTPException(
                    status_code=422,
                    detail="Invalid employee name.",
                )

            employee.full_name = value.strip()
            details.append("Name updated.")

        if "department" in changes:
            value = changes["department"]

            if value is not None and len(value.strip()) > 100:
                raise HTTPException(
                    status_code=422,
                    detail="Invalid department.",
                )

            employee.department = value.strip() if value else None
            details.append("Department updated.")

        if "is_active" in changes:
            new_status = changes["is_active"]

            if new_status != employee.is_active:
                employee.is_active = new_status

                if not new_status:
                    templates = (
                        db.query(FaceTemplate)
                        .filter(
                            FaceTemplate.employee_id == employee.id,
                            FaceTemplate.is_active.is_(True),
                        )
                        .all()
                    )

                    for template in templates:
                        template.is_active = False

                    disabled_templates = len(templates)

                    details.append(
                        f"Employee deactivated; "
                        f"{disabled_templates} face templates disabled."
                    )
                else:
                    details.append(
                        "Employee reactivated. "
                        "Previous face templates remain inactive."
                    )

        audit_employee(
            db,
            actor,
            employee,
            "employee_updated",
            " ".join(details),
            request.client.host if request.client else None,
        )

        db.commit()
        db.refresh(employee)

        return {
            "id": employee.id,
            "employee_code": employee.employee_code,
            "full_name": employee.full_name,
            "department": employee.department,
            "is_active": employee.is_active,
            "face_templates_disabled": disabled_templates,
        }

    except Exception:
        db.rollback()
        raise