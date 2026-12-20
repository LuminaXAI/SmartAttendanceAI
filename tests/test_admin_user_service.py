import pytest

from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.database import Base
from src.auth_models import AdminUser, AuthSession
from src.admin_audit_model import AdminAuditLog

from src.auth_service import PASSWORD_HASHER, create_session
from src.admin_user_service import (
    create_admin_account,
    change_admin_role,
    set_admin_active,
    reset_admin_password,
    list_admin_users,
)


NOW = datetime.now(timezone.utc)

NEW_PASSWORD = "New-Admin-Password-2026!"
RESET_PASSWORD = "Reset-Admin-Password-2026!"


@pytest.fixture
def setup_db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    with Session(engine) as db:
        admin = AdminUser(
            username="admin",
            full_name="System Administrator",
            password_hash=PASSWORD_HASHER.hash(
                "System-Admin-Password-2026!"
            ),
            role="system_admin",
            is_active=True,
            created_at_utc=NOW,
            password_changed_utc=NOW,
        )

        operator = AdminUser(
            username="operator",
            full_name="Attendance Operator",
            password_hash=PASSWORD_HASHER.hash(
                "Operator-Password-2026!"
            ),
            role="attendance_operator",
            is_active=True,
            created_at_utc=NOW,
            password_changed_utc=NOW,
        )

        db.add_all([admin, operator])
        db.commit()

        actor = {
            "id": admin.id,
            "username": admin.username,
            "role": admin.role,
        }

        yield db, actor, operator.id

    Base.metadata.drop_all(engine)
    engine.dispose()


def test_create_admin_account_and_audit(setup_db):
    db, actor, _ = setup_db

    user = create_admin_account(
        db,
        actor,
        username="newmanager",
        full_name="New Manager",
        password=NEW_PASSWORD,
        role="company_admin",
    )

    assert user.username == "newmanager"
    assert user.role == "company_admin"
    assert user.is_active is True
    assert NEW_PASSWORD not in user.password_hash
    assert PASSWORD_HASHER.verify(user.password_hash, NEW_PASSWORD)

    audit = db.query(AdminAuditLog).filter_by(
        action="user_created"
    ).one()

    assert audit.actor_username == "admin"
    assert audit.target_username == "newmanager"


def test_duplicate_username_is_rejected(setup_db):
    db, actor, _ = setup_db

    with pytest.raises(ValueError):
        create_admin_account(
            db,
            actor,
            username="operator",
            full_name="Duplicate Account",
            password=NEW_PASSWORD,
            role="auditor",
        )


def test_non_system_admin_cannot_manage_users(setup_db):
    db, actor, operator_id = setup_db

    actor["role"] = "auditor"

    with pytest.raises(PermissionError):
        set_admin_active(
            db,
            actor,
            operator_id,
            False,
        )


def test_change_role_creates_audit_record(setup_db):
    db, actor, operator_id = setup_db

    user = change_admin_role(
        db,
        actor,
        operator_id,
        "auditor",
    )

    assert user.role == "auditor"

    audit = db.query(AdminAuditLog).filter_by(
        action="role_changed"
    ).one()

    assert audit.target_username == "operator"
    assert "attendance_operator" in audit.details
    assert "auditor" in audit.details


def test_admin_cannot_demote_own_account(setup_db):
    db, actor, _ = setup_db

    with pytest.raises(ValueError):
        change_admin_role(
            db,
            actor,
            actor["id"],
            "company_admin",
        )


def test_deactivation_revokes_sessions_and_creates_audit(setup_db):
    db, actor, operator_id = setup_db

    operator = db.get(AdminUser, operator_id)

    token, session_record = create_session(db, operator, now=NOW)
    db.commit()

    user, revoked = set_admin_active(
        db,
        actor,
        operator_id,
        False,
    )

    db.refresh(session_record)

    assert user.is_active is False
    assert revoked == 1
    assert session_record.revoked_at_utc is not None

    audit = db.query(AdminAuditLog).filter_by(
        action="user_deactivated"
    ).one()

    assert audit.target_username == "operator"
    assert "Revoked sessions: 1" in audit.details


def test_password_reset_revokes_sessions(setup_db):
    db, actor, operator_id = setup_db

    operator = db.get(AdminUser, operator_id)

    _token, session_record = create_session(
        db,
        operator,
        now=NOW,
    )
    db.commit()

    user, revoked = reset_admin_password(
        db,
        actor,
        operator_id,
        RESET_PASSWORD,
    )

    db.refresh(session_record)

    assert revoked == 1
    assert PASSWORD_HASHER.verify(
        user.password_hash,
        RESET_PASSWORD,
    )
    assert session_record.revoked_at_utc is not None

    audit = db.query(AdminAuditLog).filter_by(
        action="password_reset"
    ).one()

    assert audit.target_username == "operator"
    assert RESET_PASSWORD not in (audit.details or "")


def test_admin_cannot_deactivate_self(setup_db):
    db, actor, _ = setup_db

    with pytest.raises(ValueError):
        set_admin_active(
            db,
            actor,
            actor["id"],
            False,
        )


def test_user_list_never_contains_password_hash(setup_db):
    db, _actor, _operator_id = setup_db

    users = list_admin_users(db)

    assert len(users) == 2

    for user in users:
        assert "username" in user
        assert "role" in user
        assert "password_hash" not in user
        assert "password" not in user