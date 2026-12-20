from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from src.database import SessionLocal
from src.audit_models import AttendanceClosureLog
from src.day_finalizer import finalize_workday


LABELS = {
    "absent": "غائب",
    "incomplete": "غير مكتمل",
    "present": "حاضر",
    "late": "متأخر",
    "needs_review": "يحتاج مراجعة",
    "not_due": "لم ينته الدوام",
    "not_scheduled": "غير مجدول",
    "no_schedule": "بلا جدول",
}


def print_stats(stats):
    print("\n========== CLOSURE RESULTS ==========")

    for key, label in LABELS.items():
        print(f"{label}: {stats.get(key, 0)}")

    print(f"Employees processed: {stats['processed']}")
    print(f"Daily summaries created: {stats['created']}")


def preview_closure(work_date, now_utc):
    with SessionLocal() as db:
        stats = finalize_workday(
            db,
            work_date=work_date,
            now_utc=now_utc,
            commit=False,
        )

        # Discard all preview changes.
        db.rollback()

        return stats


def execute_closure(work_date, actor):
    now_utc = datetime.now(timezone.utc)

    with SessionLocal() as db:
        stats = finalize_workday(
            db,
            work_date=work_date,
            now_utc=now_utc,
            commit=False,
        )

        if stats["processed"] == 0:
            raise RuntimeError(
                "No eligible employees were found. Nothing was saved."
            )

        if stats["not_due"] > 0:
            raise RuntimeError(
                "Some scheduled shifts have not ended. Nothing was saved."
            )

        audit = AttendanceClosureLog(
            work_date=work_date,
            actor_label=actor,
            action="finalize",
            result=(
                "review_required"
                if stats["needs_review"] > 0
                else "completed"
            ),
            executed_at_utc=now_utc,
            processed_count=stats["processed"],
            created_count=stats["created"],
            absent_count=stats["absent"],
            incomplete_count=stats["incomplete"],
            present_count=stats["present"],
            late_count=stats["late"],
            review_count=stats["needs_review"],
            note=(
                f"Not scheduled: {stats['not_scheduled']}; "
                f"No schedule: {stats['no_schedule']}; "
                f"Not due: {stats['not_due']}"
            ),
        )

        # Attendance summaries and audit record commit together.
        db.add(audit)
        db.commit()

        return stats, audit.id


def main():
    timezone_name = "Asia/Aden"
    zone = ZoneInfo(timezone_name)
    today = datetime.now(zone).date()

    print("\n========== ADMINISTRATIVE DAY CLOSURE ==========\n")
    print("This operation will modify attendance summaries.")
    print("A closure audit record will be saved in the same transaction.")
    print("The operator name is a label, not authenticated identity.\n")

    date_text = input(
        f"Work date (YYYY-MM-DD) [{today.isoformat()}]: "
    ).strip()

    work_date = date.fromisoformat(date_text) if date_text else today

    if work_date > today:
        raise ValueError("Future work dates cannot be closed.")

    actor = input("Operator name for audit record: ").strip()

    if not actor:
        raise ValueError("Operator name is required.")

    if len(actor) > 120:
        raise ValueError("Operator name must not exceed 120 characters.")

    now_utc = datetime.now(timezone.utc)

    print("\nPreparing read-only preview...")

    preview = preview_closure(work_date, now_utc)

    print_stats(preview)

    if preview["processed"] == 0:
        print("\nNo eligible employees. Closure cancelled.")
        return

    if preview["not_due"] > 0:
        print(
            "\nSome shifts have not ended yet. "
            "Closure cancelled; run it after all relevant shifts end."
        )
        return

    print("\nNo database changes have been made yet.")

    confirmation = input(
        "\nType CLOSE to permanently finalize this work date: "
    ).strip()

    if confirmation != "CLOSE":
        print("\nClosure cancelled. No changes were saved.")
        return

    stats, audit_id = execute_closure(work_date, actor)

    print_stats(stats)

    print("\n========== CLOSURE SAVED ==========")
    print(f"Work date: {work_date}")
    print(f"Operator label: {actor}")
    print(f"Audit record ID: {audit_id}")
    print("Attendance summaries and audit record committed successfully.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nClosure cancelled.")
    except Exception as exc:
        print(f"\nClosure failed: {exc}")
        print("The transaction was not committed if an error occurred.")