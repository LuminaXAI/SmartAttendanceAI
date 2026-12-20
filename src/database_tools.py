"""Safe local database maintenance commands for SmartAttendanceAI."""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.database import DATABASE_PATH, DATA_DIR, engine, init_db

ROOT = Path(__file__).resolve().parents[1]
BACKUP_DIR = ROOT / "backups"


def database_status() -> int:
    if not DATABASE_PATH.exists():
        print(f"Database not found: {DATABASE_PATH}")
        print("Run: python -m src.database_tools init")
        return 2
    with engine.connect() as connection:
        integrity = connection.exec_driver_sql("PRAGMA integrity_check").scalar_one()
        tables = connection.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).scalars().all()
        fk_errors = connection.exec_driver_sql("PRAGMA foreign_key_check").all()

    print(f"Database: {DATABASE_PATH}")
    print(f"Integrity: {integrity}")
    print(f"Tables: {len(tables)}")
    for table in tables:
        print(f"  [OK] {table}")
    print(f"Foreign-key violations: {len(fk_errors)}")
    return 0 if integrity == "ok" and not fk_errors else 2


def create_backup(destination: str | None = None) -> Path:
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"No database exists yet at {DATABASE_PATH}; there is nothing to back up."
        )
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    if destination:
        target = Path(destination).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        target = BACKUP_DIR / f"attendance-{stamp}.sqlite3"

    if target == DATABASE_PATH.resolve():
        raise ValueError("Backup destination must not be the live database file.")

    source_conn = sqlite3.connect(str(DATABASE_PATH))
    target_conn = sqlite3.connect(str(target))
    try:
        source_conn.backup(target_conn)
        result = target_conn.execute("PRAGMA integrity_check").fetchone()
        if not result or result[0] != "ok":
            raise RuntimeError(f"Backup integrity check failed: {result!r}")
    finally:
        target_conn.close()
        source_conn.close()

    print(f"Backup created: {target}")
    print(f"Size: {target.stat().st_size:,} bytes")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="SmartAttendanceAI database tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create missing tables and register schema revision")
    commands.add_parser("status", help="Check database integrity and foreign keys")
    backup_parser = commands.add_parser("backup", help="Create a consistent SQLite backup")
    backup_parser.add_argument("--output", help="Optional output .sqlite3 path")
    args = parser.parse_args()

    if args.command == "init":
        init_db()
        print(f"Database initialized: {DATABASE_PATH}")
        return 0
    if args.command == "status":
        return database_status()
    if args.command == "backup":
        create_backup(args.output)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
