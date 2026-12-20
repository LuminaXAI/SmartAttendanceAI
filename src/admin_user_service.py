import re
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from src.auth_models import AdminUser
from src.auth_service import (
    PASSWORD_HASHER,
    ROLE_PERMISSIONS,
    revoke_all_user_sessions,
)
from src.admin_audit_model import AdminAuditLog


VALID_ROLES = set(ROLE_PERMISSIONS)


def _require_system_admin(actor):
    if actor.get("role") != "system_admin":
        raise PermissionError("System administrator permission required.")


def _validate_username(value):
    username = value.strip().lower()

    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,79}", username):
        raise ValueError("Invalid username format.")

    return username


def _validate_password(password, username):
    if not isinstance(password, str):
        raise ValueError("Password is required.")

    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")

    if len(password) > 128:
        raise ValueError("Password must not exceed 128 characters.")

    if len(password.encode("utf-8")) > 1024:
        raise ValueError("Password is too long.")

    if password.strip() != password:
        raise ValueError("Password cannot start or end with whitespace.")

    if password.casefold() == username.casefold():
        raise ValueError("Password must differ from username.")


def _audit(db, actor, target, action, details, ip_address=None):
    entry = AdminAuditLog(
        actor_user_id=actor["id"],
        actor_username=actor["username"],
        actor_role=actor["role"],
        target_user_id=target.id if target else None,
        target_username=target.username if target else None,
        action=action,
        entity_type="admin_user",
        entity_id=str(target.id) if target else None,
        details=details,
        ip_address=ip_address,
        created_at_utc=datetime.now(timezone.utc),
    )

    db.add(entry)


def create_admin_account(
    db: Session,
    actor: dict,
    *,
    username: str,
    full_name: str,
    password: str,
    role: str,
    ip_address: str | None = None,
):
    _require_system_admin(actor)

    username = _validate_username(username)
    full_name = full_name.strip()

    if not 2 <= len(full_name) <= 120:
        raise ValueError("Full name must contain 2-120 characters.")

    if role not in VALID_ROLES:
        raise ValueError("Invalid account role.")

    if db.query(AdminUser).filter(
        AdminUser.username == username
    ).first():
        raise ValueError("Username already exists.")

    _validate_password(password, username)

    now = datetime.now(timezone.utc)

    user = AdminUser(
        username=username,
        full_name=full_name,
        password_hash=PASSWORD_HASHER.hash(password),
        role=role,
        is_active=True,
        created_at_utc=now,
        password_changed_utc=now,
        last_login_utc=None,
    )

    try:
        db.add(user)
        db.flush()

        _audit(
            db,
            actor,
            user,
            "user_created",
            f"Created account with role {role}.",
            ip_address,
        )

        db.commit()
        db.refresh(user)

        return user

    except Exception:
        db.rollback()
        raise


def change_admin_role(
    db: Session,
    actor: dict,
    user_id: int,
    new_role: str,
    ip_address: str | None = None,
):
    _require_system_admin(actor)

    if new_role not in VALID_ROLES:
        raise ValueError("Invalid account role.")

    target = db.get(AdminUser, user_id)

    if target is None:
        raise ValueError("User not found.")

    if target.role == new_role:
        raise ValueError("User already has this role.")

    if target.id == actor["id"] and new_role != "system_admin":
        raise ValueError("You cannot demote your own system administrator account.")

    if target.is_active and target.role == "system_admin" and new_role != "system_admin":
        count = db.query(AdminUser).filter(
            AdminUser.role == "system_admin",
            AdminUser.is_active.is_(True),
        ).count()

        if count <= 1:
            raise ValueError("Cannot demote the last active system administrator.")

    old_role = target.role

    try:
        target.role = new_role

        _audit(
            db,
            actor,
            target,
            "role_changed",
            f"Role changed from {old_role} to {new_role}.",
            ip_address,
        )

        db.commit()
        db.refresh(target)

        return target

    except Exception:
        db.rollback()
        raise


def set_admin_active(
    db: Session,
    actor: dict,
    user_id: int,
    is_active: bool,
    ip_address: str | None = None,
):
    _require_system_admin(actor)

    target = db.get(AdminUser, user_id)

    if target is None:
        raise ValueError("User not found.")

    if target.id == actor["id"] and not is_active:
        raise ValueError("You cannot deactivate your own account.")

    if target.is_active == is_active:
        raise ValueError("Account already has this status.")

    if (
        not is_active
        and target.role == "system_admin"
        and target.is_active
    ):
        count = db.query(AdminUser).filter(
            AdminUser.role == "system_admin",
            AdminUser.is_active.is_(True),
        ).count()

        if count <= 1:
            raise ValueError("Cannot deactivate the last active system administrator.")

    try:
        target.is_active = is_active

        revoked_count = 0

        if not is_active:
            revoked_count = revoke_all_user_sessions(
                db,
                target.id,
            )

        action = "user_activated" if is_active else "user_deactivated"

        details = (
            "Account activated."
            if is_active
            else f"Account deactivated. Revoked sessions: {revoked_count}."
        )

        _audit(
            db,
            actor,
            target,
            action,
            details,
            ip_address,
        )

        db.commit()
        db.refresh(target)

        return target, revoked_count

    except Exception:
        db.rollback()
        raise


def reset_admin_password(
    db: Session,
    actor: dict,
    user_id: int,
    new_password: str,
    ip_address: str | None = None,
):
    _require_system_admin(actor)

    target = db.get(AdminUser, user_id)

    if target is None:
        raise ValueError("User not found.")

    _validate_password(new_password, target.username)

    try:
        target.password_hash = PASSWORD_HASHER.hash(new_password)
        target.password_changed_utc = datetime.now(timezone.utc)

        revoked_count = revoke_all_user_sessions(
            db,
            target.id,
        )

        _audit(
            db,
            actor,
            target,
            "password_reset",
            f"Password reset. Revoked sessions: {revoked_count}.",
            ip_address,
        )

        db.commit()

        return target, revoked_count

    except Exception:
        db.rollback()
        raise


def list_admin_users(db: Session):
    users = (
        db.query(AdminUser)
        .order_by(AdminUser.id.asc())
        .all()
    )

    return [
        {
            "id": user.id,
            "username": user.username,
            "full_name": user.full_name,
            "role": user.role,
            "is_active": user.is_active,
            "created_at_utc": user.created_at_utc.isoformat(),
            "last_login_utc": (
                user.last_login_utc.isoformat()
                if user.last_login_utc else None
            ),
        }
        for user in users
    ]