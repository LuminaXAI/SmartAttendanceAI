from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from starlette.responses import JSONResponse

from src.database import SessionLocal
from src.admin_audit_model import AdminAuditLog
from src.admin_user_service import (
    create_admin_account,
    change_admin_role,
    set_admin_active,
    reset_admin_password,
    list_admin_users,
)


router = APIRouter(prefix="/api/admin", tags=["Admin Management"])


def get_admin_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class CreateUserBody(BaseModel):
    username: str = Field(min_length=3, max_length=80)
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=12, max_length=128)
    role: Literal[
        "system_admin",
        "company_admin",
        "attendance_operator",
        "auditor",
    ]


class ChangeRoleBody(BaseModel):
    role: Literal[
        "system_admin",
        "company_admin",
        "attendance_operator",
        "auditor",
    ]


class ChangeStatusBody(BaseModel):
    is_active: bool


class ResetPasswordBody(BaseModel):
    new_password: str = Field(min_length=12, max_length=128)


def get_actor(request: Request):
    actor = getattr(request.state, "auth_user", None)

    if actor is None:
        raise HTTPException(status_code=401, detail="Authentication required.")

    return actor


def verify_same_origin(request: Request):
    from urllib.parse import urlsplit

    origin = request.headers.get("origin")

    if not origin:
        raise HTTPException(status_code=403, detail="Origin header required.")

    parsed = urlsplit(origin)

    if (
        parsed.scheme.lower() != request.url.scheme.lower()
        or parsed.netloc.lower() != request.url.netloc.lower()
    ):
        raise HTTPException(status_code=403, detail="Invalid request origin.")


def get_client_ip(request: Request):
    return request.client.host if request.client else None


def service_error(exc):
    message = str(exc)

    if "not found" in message.lower():
        return HTTPException(status_code=404, detail=message)

    return HTTPException(status_code=400, detail=message)


@router.get("/users")
def users(
    request: Request,
    db: Session = Depends(get_admin_db),
):
    get_actor(request)
    return list_admin_users(db)


@router.post("/users", status_code=201)
def create_user(
    body: CreateUserBody,
    request: Request,
    db: Session = Depends(get_admin_db),
):
    verify_same_origin(request)
    actor = get_actor(request)

    try:
        user = create_admin_account(
            db,
            actor,
            username=body.username,
            full_name=body.full_name,
            password=body.password,
            role=body.role,
            ip_address=get_client_ip(request),
        )

        return {
            "status": "created",
            "user": {
                "id": user.id,
                "username": user.username,
                "full_name": user.full_name,
                "role": user.role,
                "is_active": user.is_active,
            },
        }

    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Username already exists.")

    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    except ValueError as exc:
        raise service_error(exc)


@router.patch("/users/{user_id}/role")
def update_role(
    user_id: int,
    body: ChangeRoleBody,
    request: Request,
    db: Session = Depends(get_admin_db),
):
    verify_same_origin(request)
    actor = get_actor(request)

    try:
        user = change_admin_role(
            db,
            actor,
            user_id,
            body.role,
            get_client_ip(request),
        )

        return {
            "status": "role_updated",
            "user_id": user.id,
            "role": user.role,
        }

    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    except ValueError as exc:
        raise service_error(exc)


@router.patch("/users/{user_id}/status")
def update_status(
    user_id: int,
    body: ChangeStatusBody,
    request: Request,
    db: Session = Depends(get_admin_db),
):
    verify_same_origin(request)
    actor = get_actor(request)

    try:
        user, revoked = set_admin_active(
            db,
            actor,
            user_id,
            body.is_active,
            get_client_ip(request),
        )

        return {
            "status": "updated",
            "user_id": user.id,
            "is_active": user.is_active,
            "revoked_sessions": revoked,
        }

    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    except ValueError as exc:
        raise service_error(exc)


@router.post("/users/{user_id}/reset-password")
def reset_password(
    user_id: int,
    body: ResetPasswordBody,
    request: Request,
    db: Session = Depends(get_admin_db),
):
    verify_same_origin(request)
    actor = get_actor(request)

    try:
        _user, revoked = reset_admin_password(
            db,
            actor,
            user_id,
            body.new_password,
            get_client_ip(request),
        )

        response = JSONResponse({
            "status": "password_reset",
            "user_id": user_id,
            "revoked_sessions": revoked,
        })

        if user_id == actor["id"]:
            response.delete_cookie(
                key="smartattendance_session",
                path="/",
                httponly=True,
                samesite="strict",
            )

        return response

    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    except ValueError as exc:
        raise service_error(exc)


@router.get("/audit")
def audit_records(
    request: Request,
    limit: int = 50,
    db: Session = Depends(get_admin_db),
):
    get_actor(request)

    if not 1 <= limit <= 100:
        raise HTTPException(status_code=400, detail="Limit must be 1-100.")

    rows = (
        db.query(AdminAuditLog)
        .order_by(AdminAuditLog.id.desc())
        .limit(limit)
        .all()
    )

    return [
        {
            "id": row.id,
            "actor_username": row.actor_username,
            "actor_role": row.actor_role,
            "target_username": row.target_username,
            "action": row.action,
            "entity_type": row.entity_type,
            "entity_id": row.entity_id,
            "details": row.details,
            "ip_address": row.ip_address,
            "created_at_utc": row.created_at_utc.isoformat(),
        }
        for row in rows
    ]