from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    create_engine,
    event,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker,
)
from sqlalchemy.types import TypeDecorator


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATABASE_PATH = DATA_DIR / "attendance.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)


class UTCDateTime(TypeDecorator):
    """Store UTC timestamps consistently, including with SQLite."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None

        if value.tzinfo is None:
            raise ValueError("Datetime values must include a timezone.")

        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value, dialect):
        if value is None:
            return None

        return value.replace(tzinfo=timezone.utc)


class Base(DeclarativeBase):
    pass


class SchemaMigration(Base):
    """Applied schema revisions; stored in the same local database."""

    __tablename__ = "schema_migrations"

    revision: Mapped[str] = mapped_column(String(80), primary_key=True)
    applied_at_utc: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class Employee(Base):
    __tablename__ = "employees"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_code: Mapped[str] = mapped_column(
        String(32), unique=True, nullable=False, index=True
    )
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    department: Mapped[str | None] = mapped_column(String(100))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class FaceTemplate(Base):
    __tablename__ = "face_templates"

    __table_args__ = (
        CheckConstraint(
            "quality_score >= 0 AND quality_score <= 1",
            name="ck_face_template_quality",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Encrypted feature vector. Never store raw face images here.
    encrypted_embedding: Mapped[bytes] = mapped_column(
        LargeBinary, nullable=False
    )

    model_name: Mapped[str] = mapped_column(
        String(40), default="SFace", nullable=False
    )
    model_version: Mapped[str] = mapped_column(
        String(40), default="2021dec", nullable=False
    )
    vector_dimension: Mapped[int] = mapped_column(
        Integer, default=128, nullable=False
    )
    quality_score: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class AttendanceEvent(Base):
    __tablename__ = "attendance_events"

    __table_args__ = (
        CheckConstraint(
            "event_type IN ('check_in', 'check_out')",
            name="ck_attendance_event_type",
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_attendance_confidence",
        ),
        CheckConstraint(
            "decision_status IN ('accepted', 'needs_review')",
            name="ck_attendance_decision",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    event_type: Mapped[str] = mapped_column(String(10), nullable=False)
    occurred_at_utc: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False
    )

    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    camera_id: Mapped[str | None] = mapped_column(String(60))

    decision_status: Mapped[str] = mapped_column(
        String(20), default="needs_review", nullable=False
    )
    review_note: Mapped[str | None] = mapped_column(String(300))

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(timezone.utc), nullable=False
    )


engine = create_engine(
    f"sqlite:///{DATABASE_PATH.as_posix()}",
    connect_args={"check_same_thread": False},
)


@event.listens_for(engine, "connect")
def enable_sqlite_foreign_keys(connection, _record):
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


SCHEMA_REVISION = "2026_12_20_01"


def _register_all_models():
    """Import model modules before create_all so every table is registered."""
    from importlib import import_module

    modules = (
        "src.auth_models",
        "src.scheduling",
        "src.audit_models",
        "src.admin_audit_model",
        "src.workforce_models",
        "src.leave_models",
        "src.payroll_models",
    )
    for module_name in modules:
        import_module(module_name)


def init_db():
    """Create any missing tables without dropping or rewriting existing data.

    SQLAlchemy create_all is intentionally additive: existing tables and rows
    are left in place. Column changes must be introduced by a new explicit
    migration revision rather than silently altering a live SQLite database.
    """
    _register_all_models()
    Base.metadata.create_all(bind=engine)

    with SessionLocal.begin() as session:
        exists = session.get(SchemaMigration, SCHEMA_REVISION)
        if exists is None:
            session.add(SchemaMigration(revision=SCHEMA_REVISION))

    return tuple(sorted(Base.metadata.tables.keys()))


