from datetime import datetime, timezone

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.database import Base, Employee
from src.auth_models import AdminUser
from src.auth_service import PASSWORD_HASHER

from src.api import app, get_db
from src.auth_web import get_auth_db


PASSWORD = "Integration-Test-Password-2026!"


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    now = datetime.now(timezone.utc)

    with Session(engine) as db:
        admin = AdminUser(
            username="admin",
            full_name="Test Administrator",
            password_hash=PASSWORD_HASHER.hash(PASSWORD),
            role="system_admin",
            is_active=True,
            created_at_utc=now,
            password_changed_utc=now,
        )

        employee = Employee(
            employee_code="TEST-001",
            full_name="Test Employee",
            is_active=True,
        )

        db.add_all([admin, employee])
        db.commit()

    def override_db():
        with Session(engine) as db:
            yield db

    old_overrides = app.dependency_overrides.copy()
    old_factory = app.state.session_factory

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_db] = override_db
    app.state.session_factory = lambda: Session(engine)

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(old_overrides)
        app.state.session_factory = old_factory
        Base.metadata.drop_all(engine)
        engine.dispose()


def login(client):
    return client.post(
        "/login",
        data={
            "username": "admin",
            "password": PASSWORD,
        },
        follow_redirects=False,
    )


def test_dashboard_redirects_unauthenticated_user(client):
    response = client.get("/", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_api_rejects_unauthenticated_user(client):
    response = client.get("/api/employees")

    assert response.status_code == 401


def test_invalid_password_does_not_create_session(client):
    response = client.post(
        "/login",
        data={
            "username": "admin",
            "password": "Wrong-Password",
        },
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/login?error=1"
    assert "smartattendance_session" not in client.cookies


def test_successful_login_protects_dashboard_and_api(client):
    response = login(client)

    assert response.status_code == 303
    assert response.headers["location"] == "/"

    cookie_header = response.headers.get("set-cookie", "").lower()

    assert "httponly" in cookie_header
    assert "samesite=strict" in cookie_header

    me = client.get("/api/me")

    assert me.status_code == 200
    assert me.json()["username"] == "admin"
    assert me.json()["role"] == "system_admin"

    dashboard = client.get("/")

    assert dashboard.status_code == 200
    assert "SmartAttendanceAI" in dashboard.text
    assert "تسجيل الخروج" in dashboard.text

    employees = client.get("/api/employees")

    assert employees.status_code == 200
    assert employees.json()[0]["employee_code"] == "TEST-001"


def test_logout_revokes_session(client):
    response = login(client)
    assert response.status_code == 303

    logout = client.post(
        "/logout",
        follow_redirects=False,
    )

    assert logout.status_code == 303
    assert logout.headers["location"] == "/login"

    response = client.get("/api/employees")

    assert response.status_code == 401


def test_health_endpoint_remains_public(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"