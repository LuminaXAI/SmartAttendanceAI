import re
from getpass import getpass
from datetime import datetime, timezone

from argon2 import PasswordHasher, Type
from sqlalchemy import select, func, text

from src.database import SessionLocal
from src.auth_models import AdminUser


PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)


def validate_username(value):
    username = value.strip().lower()

    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,79}", username):
        raise ValueError(
            "Username must contain 3-80 characters: "
            "English letters, numbers, dots, underscores or hyphens."
        )

    return username


def validate_full_name(value):
    name = value.strip()

    if not 2 <= len(name) <= 120:
        raise ValueError("Full name must contain 2-120 characters.")

    return name


def validate_password(password, username):
    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")

    if len(password) > 128:
        raise ValueError("Password must not exceed 128 characters.")

    if len(password.encode("utf-8")) > 1024:
        raise ValueError("Password is too long.")

    if password.strip() != password:
        raise ValueError(
            "Password must not begin or end with whitespace."
        )

    if password.casefold() == username.casefold():
        raise ValueError("Password must differ from username.")


def create_first_admin():
    print("\n========== INITIAL ADMINISTRATOR SETUP ==========\n")

    print("This tool creates the first system administrator only.")
    print("The password is hidden while typing.")
    print("Do not reuse your personal email or Windows password.\n")

    username = validate_username(
        input("Administrator username: ")
    )

    full_name = validate_full_name(
        input("Administrator full name: ")
    )

    password = getpass("Administrator password: ")
    confirmation = getpass("Confirm password: ")

    if password != confirmation:
        raise ValueError("Passwords do not match.")

    validate_password(password, username)

    password_hash = PASSWORD_HASHER.hash(password)
    now = datetime.now(timezone.utc)

    with SessionLocal() as db:
        try:
            # SQLite write lock prevents two simultaneous bootstrap operations.
            db.execute(text("BEGIN IMMEDIATE"))

            existing_count = db.scalar(
                select(func.count()).select_from(AdminUser)
            )

            if existing_count:
                db.rollback()
                raise RuntimeError(
                    "An administrator already exists. "
                    "Initial setup is permanently closed."
                )

            admin = AdminUser(
                username=username,
                password_hash=password_hash,
                full_name=full_name,
                role="system_admin",
                is_active=True,
                created_at_utc=now,
                password_changed_utc=now,
                last_login_utc=None,
            )

            db.add(admin)
            db.commit()

            print("\n========== ADMINISTRATOR CREATED ==========")
            print(f"Account ID: {admin.id}")
            print(f"Username: {admin.username}")
            print(f"Full name: {admin.full_name}")
            print(f"Role: {admin.role}")
            print("Password storage: Argon2id")
            print("Original password was not stored.")
            print("\nInitial administrator setup completed.")

        except Exception:
            db.rollback()
            raise


if __name__ == "__main__":
    try:
        create_first_admin()
    except KeyboardInterrupt:
        print("\nAdministrator setup cancelled.")
    except Exception as exc:
        print(f"\nAdministrator setup failed: {exc}")