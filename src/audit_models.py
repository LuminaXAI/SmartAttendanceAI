from sqlalchemy import (
    CheckConstraint,
    Date,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base, UTCDateTime


class AttendanceClosureLog(Base):
    __tablename__ = "attendance_closure_logs"

    __table_args__ = (
        CheckConstraint(
            "processed_count >= 0 AND created_count >= 0",
            name="ck_closure_counts",
        ),
        CheckConstraint(
            "absent_count >= 0 AND incomplete_count >= 0 "
            "AND present_count >= 0 AND late_count >= 0 "
            "AND review_count >= 0",
            name="ck_closure_status_counts",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )

    work_date: Mapped[object] = mapped_column(
        Date, nullable=False, index=True
    )

    actor_label: Mapped[str] = mapped_column(
        String(120), nullable=False
    )

    action: Mapped[str] = mapped_column(
        String(20), default="finalize", nullable=False
    )

    result: Mapped[str] = mapped_column(
        String(20), default="completed", nullable=False
    )

    executed_at_utc: Mapped[object] = mapped_column(
        UTCDateTime(), nullable=False
    )

    processed_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    created_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    absent_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    incomplete_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    present_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    late_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    review_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    note: Mapped[str | None] = mapped_column(
        String(500)
    )