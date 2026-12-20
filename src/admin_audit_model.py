from sqlalchemy import ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base, UTCDateTime

# Register the referenced table in the same SQLAlchemy metadata.
from src.auth_models import AdminUser


class AdminAuditLog(Base):
    __tablename__ = "admin_audit_logs"

    __table_args__ = (
        Index(
            "ix_admin_audit_actor_time",
            "actor_user_id",
            "created_at_utc",
        ),
        Index(
            "ix_admin_audit_target_time",
            "target_user_id",
            "created_at_utc",
        ),
        Index(
            "ix_admin_audit_created_at",
            "created_at_utc",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    actor_user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("admin_users.id", ondelete="RESTRICT"),
        nullable=False,
    )

    actor_username: Mapped[str] = mapped_column(
        String(80), nullable=False
    )

    actor_role: Mapped[str] = mapped_column(
        String(30), nullable=False
    )

    target_user_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("admin_users.id", ondelete="SET NULL"),
        nullable=True,
    )

    target_username: Mapped[str | None] = mapped_column(String(80))
    action: Mapped[str] = mapped_column(String(80), nullable=False)

    entity_type: Mapped[str] = mapped_column(
        String(40), default="admin_user", nullable=False
    )

    entity_id: Mapped[str | None] = mapped_column(String(80))
    details: Mapped[str | None] = mapped_column(String(1000))
    ip_address: Mapped[str | None] = mapped_column(String(45))

    created_at_utc: Mapped[object] = mapped_column(
        UTCDateTime(), nullable=False
    )