from datetime import datetime, timezone

import numpy as np
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.database import Base, Employee, FaceTemplate
from src.auth_models import AdminUser
from src.admin_audit_model import AdminAuditLog
from src.security import get_fernet

import src.face_enrollment_service as service


@pytest.fixture
def face_environment(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    factory = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )

    with factory() as db:
        admin = AdminUser(
            username="admin",
            full_name="Test Administrator",
            password_hash="test-hash",
            role="system_admin",
            is_active=True,
            created_at_utc=datetime.now(timezone.utc),
            password_changed_utc=datetime.now(timezone.utc),
        )

        employee = Employee(
            employee_code="FACE-001",
            full_name="Face Test Employee",
            is_active=True,
        )

        db.add_all([admin, employee])
        db.commit()

        admin_id = admin.id
        employee_id = employee.id

    samples = [
        {
            "vector": np.arange(1, 129, dtype=np.float32),
            "quality": 0.95,
        }
        for _ in range(5)
    ]

    monkeypatch.setattr(service, "SessionLocal", factory)
    monkeypatch.setattr(service, "validate_models", lambda: None)
    monkeypatch.setattr(
        service,
        "collect_face_samples",
        lambda registered_templates: samples,
    )

    actor = {
        "id": admin_id,
        "username": "admin",
        "role": "system_admin",
    }

    yield factory, engine, employee_id, actor

    Base.metadata.drop_all(engine)
    engine.dispose()


def test_enrollment_saves_five_encrypted_templates(face_environment):
    factory, _engine, employee_id, actor = face_environment

    result = service.enroll_face_for_employee(
        employee_id,
        actor,
        "127.0.0.1",
    )

    assert result["face_enrolled"] is True
    assert result["templates_saved"] == 5

    with factory() as db:
        templates = (
            db.query(FaceTemplate)
            .filter(
                FaceTemplate.employee_id == employee_id,
                FaceTemplate.is_active.is_(True),
            )
            .all()
        )

        assert len(templates) == 5

        cipher = get_fernet()

        for template in templates:
            raw = cipher.decrypt(template.encrypted_embedding)
            vector = np.frombuffer(raw, dtype=np.float32)

            assert vector.size == 128
            assert np.isfinite(vector).all()

        audit = db.query(AdminAuditLog).filter_by(
            action="face_templates_enrolled"
        ).one()

        assert audit.target_username == "FACE-001"
        assert "5 encrypted" in audit.details


def test_duplicate_enrollment_is_rejected(face_environment, monkeypatch):
    factory, _engine, employee_id, actor = face_environment

    cipher = get_fernet()

    with factory() as db:
        db.add(
            FaceTemplate(
                employee_id=employee_id,
                encrypted_embedding=cipher.encrypt(
                    np.ones(128, dtype=np.float32).tobytes()
                ),
                model_name="SFace",
                model_version="2021dec",
                vector_dimension=128,
                quality_score=0.95,
                is_active=True,
            )
        )
        db.commit()

    def camera_must_not_open(registered_templates):
        raise AssertionError("Camera should not open for duplicate enrollment.")

    monkeypatch.setattr(
        service,
        "collect_face_samples",
        camera_must_not_open,
    )

    with pytest.raises(ValueError, match="already has active"):
        service.enroll_face_for_employee(
            employee_id,
            actor,
        )


def test_inactive_employee_cannot_be_enrolled(face_environment):
    factory, _engine, employee_id, actor = face_environment

    with factory() as db:
        employee = db.get(Employee, employee_id)
        employee.is_active = False
        db.commit()

    with pytest.raises(ValueError, match="inactive"):
        service.enroll_face_for_employee(
            employee_id,
            actor,
        )


def test_non_admin_role_cannot_enroll(face_environment):
    _factory, _engine, employee_id, actor = face_environment
    actor["role"] = "auditor"

    with pytest.raises(PermissionError):
        service.enroll_face_for_employee(
            employee_id,
            actor,
        )


def test_face_enrollment_route_is_registered():
    from src.api import app

    path = "/api/employees/{employee_id}/enroll-face"

    assert path in app.openapi()["paths"]


def test_employee_dashboard_has_face_enrollment_button():
    from src.api import DASHBOARD_HTML

    assert "enrollEmployeeFace" in DASHBOARD_HTML
    assert "face_enrolled" in DASHBOARD_HTML
    assert "تسجيل الوجه" in DASHBOARD_HTML