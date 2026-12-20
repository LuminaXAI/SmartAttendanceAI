from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field


router = APIRouter(tags=["Biometric Enrollment"])


class FaceEnrollmentRequest(BaseModel):
    authorization_confirmed: bool = Field(...)


@router.post("/api/employees/{employee_id}/enroll-face")
def enroll_employee_face(
    employee_id: int,
    body: FaceEnrollmentRequest,
    request: Request,
):
    actor = getattr(request.state, "auth_user", None)

    if actor is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    if actor.get("role") not in (
        "system_admin",
        "company_admin",
    ):
        raise HTTPException(
            status_code=403,
            detail="Employee management permission required.",
        )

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

    if not body.authorization_confirmed:
        raise HTTPException(
            status_code=400,
            detail="Biometric authorization confirmation is required.",
        )

    from src.face_enrollment_service import enroll_face_for_employee

    try:
        return enroll_face_for_employee(
            employee_id=employee_id,
            actor=actor,
            ip_address=(
                request.client.host if request.client else None
            ),
        )

    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))