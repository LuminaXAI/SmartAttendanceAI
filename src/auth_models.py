from sqlalchemy import (
    Boolean,
    CheckConstraint,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base, UTCDateTime


class AdminUser(Base):
    __tablename__ = "admin_users"

    __table_args__ = (
        CheckConstraint(
            "role IN ('system_admin', 'company_admin', "
            "'attendance_operator', 'auditor')",
            name="ck_admin_user_role",
        ),
        UniqueConstraint(
            "username",
            name="uq_admin_username",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
    )

    username: Mapped[str] = mapped_column(
        String(80),
        nullable=False,
        index=True,
    )

    # Argon2id hash only. Never store the original password.
    password_hash: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    full_name: Mapped[str] = mapped_column(
        String(120),
        nullable=False,
    )

    role: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="company_admin",
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )

    created_at_utc: Mapped[object] = mapped_column(
        UTCDateTime(),
        nullable=False,
    )

    last_login_utc: Mapped[object | None] = mapped_column(
        UTCDateTime(),
    )

    password_changed_utc: Mapped[object | None] = mapped_column(
        UTCDateTime(),
    )


class AuthSession(Base):
    __tablename__ = "auth_sessions"

    __table_args__ = (
        UniqueConstraint(
            "token_hash",
            name="uq_auth_session_token_hash",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
    )

    user_id: Mapped[int] = mapped_column(
        ForeignKey("admin_users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # SHA-256 digest of a random session token.
    # The original token is only sent in an HttpOnly cookie.
    token_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    created_at_utc: Mapped[object] = mapped_column(
        UTCDateTime(),
        nullable=False,
    )

    expires_at_utc: Mapped[object] = mapped_column(
        UTCDateTime(),
        nullable=False,
        index=True,
    )

    revoked_at_utc: Mapped[object | None] = mapped_column(
        UTCDateTime(),
    )


if __name__ == "__main__":
    from sqlalchemy import inspect
    from src.database import engine

    Base.metadata.create_all(bind=engine, tables=[
        AdminUser.__table__,
        AuthSession.__table__,
    ])

    inspector = inspect(engine)

    for name in ("admin_users", "auth_sessions"):
        assert inspector.has_table(name)
        print(f"[OK] {name}")
        print(
            "Columns:",
            len(inspector.get_columns(name)),
        )

    print("Authentication database schema: OK")