from datetime import datetime, timedelta, timezone

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from argon2 import PasswordHasher, Type

from src.database import Base
from src.auth_models import AdminUser, AuthSession

from src.auth_service import (
    authenticate,
    create_session,
    get_session_user,
    revoke_session,
    revoke_all_user_sessions,
    has_permission,
    hash_session_token,
)


HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)

PASSWORD = "Test-Password-Strong-2026!"
NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    with Session(engine) as session:
        user = AdminUser(
            username="admin",
            full_name="Test Administrator",
            password_hash=HASHER.hash(PASSWORD),
            role="system_admin",
            is_active=True,
            created_at_utc=NOW,
            password_changed_utc=NOW,
        )

        session.add(user)
        session.commit()

        yield session

    Base.metadata.drop_all(engine)
    engine.dispose()


def test_valid_login(db):
    user = authenticate(
        db,
        "Admin",
        PASSWORD,
        now=NOW,
    )

    assert user is not None
    assert user.username == "admin"
    assert user.last_login_utc == NOW


def test_wrong_password_is_rejected(db):
    user = authenticate(
        db,
        "admin",
        "Wrong-Password-2026!",
        now=NOW,
    )

    assert user is None


def test_unknown_username_is_rejected(db):
    user = authenticate(
        db,
        "unknown",
        PASSWORD,
        now=NOW,
    )

    assert user is None


def test_inactive_account_cannot_login(db):
    user = db.query(AdminUser).one()
    user.is_active = False
    db.flush()

    result = authenticate(
        db,
        "admin",
        PASSWORD,
        now=NOW,
    )

    assert result is None


def test_session_token_is_not_stored_as_plaintext(db):
    user = db.query(AdminUser).one()

    token, session_record = create_session(
        db,
        user,
        now=NOW,
    )

    db.commit()

    assert token
    assert session_record.token_hash == hash_session_token(token)
    assert session_record.token_hash != token
    assert get_session_user(db, token, now=NOW).id == user.id


def test_expired_session_is_rejected(db):
    user = db.query(AdminUser).one()

    old_time = NOW - timedelta(hours=10)

    token, _ = create_session(
        db,
        user,
        now=old_time,
    )

    db.commit()

    assert get_session_user(db, token, now=NOW) is None


def test_revoked_session_is_rejected(db):
    user = db.query(AdminUser).one()

    token, _ = create_session(
        db,
        user,
        now=NOW,
    )

    db.commit()

    assert revoke_session(db, token, now=NOW)
    db.commit()

    assert get_session_user(db, token, now=NOW) is None


def test_all_sessions_can_be_revoked(db):
    user = db.query(AdminUser).one()

    token_one, _ = create_session(db, user, now=NOW)
    token_two, _ = create_session(db, user, now=NOW)

    db.commit()

    count = revoke_all_user_sessions(
        db,
        user.id,
        now=NOW,
    )

    db.commit()

    assert count == 2
    assert get_session_user(db, token_one, now=NOW) is None
    assert get_session_user(db, token_two, now=NOW) is None


def test_system_admin_permissions(db):
    user = db.query(AdminUser).one()

    assert has_permission(user, "users.manage")
    assert has_permission(user, "attendance.close")
    assert not has_permission(user, "unknown.permission")


def test_unknown_role_has_no_permissions(db):
    user = db.query(AdminUser).one()
    user.role = "unknown_role"

    assert not has_permission(user, "dashboard.read")