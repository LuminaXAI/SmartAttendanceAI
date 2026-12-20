import hashlib
import secrets

from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher, Type
from argon2.exceptions import (
    VerificationError,
    VerifyMismatchError,
    InvalidHashError,
)

from sqlalchemy.orm import Session

from src.auth_models import AdminUser, AuthSession


PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)

SESSION_LIFETIME = timedelta(hours=8)

ROLE_PERMISSIONS = {
    "system_admin": {
        "dashboard.read",
        "employees.read",
        "employees.manage",
        "attendance.read",
        "attendance.manage",
        "attendance.close",
        "users.manage",
        "audit.read",
    },
    "company_admin": {
        "dashboard.read",
        "employees.read",
        "employees.manage",
        "attendance.read",
        "attendance.manage",
        "attendance.close",
        "audit.read",
    },
    "attendance_operator": {
        "dashboard.read",
        "employees.read",
        "attendance.read",
        "attendance.manage",
    },
    "auditor": {
        "dashboard.read",
        "employees.read",
        "attendance.read",
        "audit.read",
    },
}


def utc_now():
    return datetime.now(timezone.utc)


def hash_session_token(token: str) -> str:
    if not isinstance(token, str) or not token:
        raise ValueError("A valid session token is required.")

    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def authenticate(
    db: Session,
    username: str,
    password: str,
    now: datetime | None = None,
) -> AdminUser | None:

    if not isinstance(username, str) or not isinstance(password, str):
        return None

    normalized_username = username.strip().lower()

    if not normalized_username or not password:
        return None

    if len(password.encode("utf-8")) > 1024:
        return None

    user = (
        db.query(AdminUser)
        .filter(AdminUser.username == normalized_username)
        .first()
    )

    if user is None:
        return None

    try:
        valid = PASSWORD_HASHER.verify(
            user.password_hash,
            password,
        )
    except (
        VerifyMismatchError,
        VerificationError,
        InvalidHashError,
    ):
        return None

    if not valid or not user.is_active:
        return None

    if PASSWORD_HASHER.check_needs_rehash(user.password_hash):
        user.password_hash = PASSWORD_HASHER.hash(password)

    user.last_login_utc = now or utc_now()

    db.flush()

    return user


def create_session(
    db: Session,
    user: AdminUser,
    now: datetime | None = None,
) -> tuple[str, AuthSession]:

    if not user.is_active:
        raise ValueError("Inactive accounts cannot create sessions.")

    created_at = now or utc_now()

    token = secrets.token_urlsafe(48)

    session_record = AuthSession(
        user_id=user.id,
        token_hash=hash_session_token(token),
        created_at_utc=created_at,
        expires_at_utc=created_at + SESSION_LIFETIME,
        revoked_at_utc=None,
    )

    db.add(session_record)
    db.flush()

    return token, session_record


def get_session_user(
    db: Session,
    token: str | None,
    now: datetime | None = None,
) -> AdminUser | None:

    if not token:
        return None

    current_time = now or utc_now()

    try:
        digest = hash_session_token(token)
    except ValueError:
        return None

    session_record = (
        db.query(AuthSession)
        .filter(AuthSession.token_hash == digest)
        .first()
    )

    if session_record is None:
        return None

    if session_record.revoked_at_utc is not None:
        return None

    if session_record.expires_at_utc <= current_time:
        return None

    user = db.get(AdminUser, session_record.user_id)

    if user is None or not user.is_active:
        return None

    return user


def revoke_session(
    db: Session,
    token: str | None,
    now: datetime | None = None,
) -> bool:

    if not token:
        return False

    try:
        digest = hash_session_token(token)
    except ValueError:
        return False

    session_record = (
        db.query(AuthSession)
        .filter(AuthSession.token_hash == digest)
        .first()
    )

    if session_record is None or session_record.revoked_at_utc is not None:
        return False

    session_record.revoked_at_utc = now or utc_now()

    db.flush()

    return True


def has_permission(user: AdminUser, permission: str) -> bool:
    permissions = ROLE_PERMISSIONS.get(user.role, set())
    return permission in permissions


def revoke_all_user_sessions(
    db: Session,
    user_id: int,
    now: datetime | None = None,
) -> int:

    current_time = now or utc_now()

    sessions = (
        db.query(AuthSession)
        .filter(
            AuthSession.user_id == user_id,
            AuthSession.revoked_at_utc.is_(None),
        )
        .all()
    )

    for session_record in sessions:
        session_record.revoked_at_utc = current_time

    db.flush()

    return len(sessions)