import numpy as np

from src.database import SessionLocal, Employee, FaceTemplate
from src.security import get_fernet
from src.enrollment import validate_models, collect_face_samples


REQUIRED_SAMPLES = 5
VECTOR_DIMENSION = 128


def enroll_existing_employee():
    print("\n========== EMPLOYEE FACE ENROLLMENT ==========\n")

    employee_code = input("Employee code: ").strip().upper()

    if not employee_code:
        raise ValueError("Employee code is required.")

    # Verify that the employee exists and is active.
    with SessionLocal() as db:
        employee = (
            db.query(Employee)
            .filter(
                Employee.employee_code == employee_code,
                Employee.is_active.is_(True),
            )
            .first()
        )

        if employee is None:
            raise ValueError(
                "Active employee not found. Register the employee first."
            )

        active_count = (
            db.query(FaceTemplate)
            .filter(
                FaceTemplate.employee_id == employee.id,
                FaceTemplate.is_active.is_(True),
            )
            .count()
        )

        employee_name = employee.full_name
        employee_id = employee.id

    if active_count > 0:
        print(f"\nEmployee: {employee_name}")
        print(f"Active face templates: {active_count}")
        print("This employee is already enrolled.")
        print("No templates were changed or added.")
        return

    print(f"\nEmployee: {employee_name}")
    print(f"Employee code: {employee_code}")

    print(
        "\nConfirm that the employee has been appropriately informed "
        "and that the organization has verified a valid legal basis "
        "for biometric processing under applicable law."
    )

    confirmation = input(
        "\nType YES to authorize this enrollment: "
    ).strip()

    if confirmation != "YES":
        print("\nEnrollment cancelled. No data was changed.")
        return

    validate_models()

    # Capture samples before opening a database write transaction.
    samples = collect_face_samples()

    if len(samples) != REQUIRED_SAMPLES:
        raise RuntimeError(
            f"Expected {REQUIRED_SAMPLES} samples, got {len(samples)}."
        )

    cipher = get_fernet()
    prepared_templates = []

    for sample in samples:
        vector = np.asarray(
            sample["vector"],
            dtype=np.float32,
        ).reshape(-1)

        if vector.size != VECTOR_DIMENSION:
            raise ValueError("Invalid SFace vector dimension.")

        if not np.isfinite(vector).all():
            raise ValueError("Face vector contains invalid values.")

        encrypted_vector = cipher.encrypt(vector.tobytes())

        prepared_templates.append(
            {
                "encrypted_embedding": encrypted_vector,
                "quality_score": float(sample["quality"]),
            }
        )

    # Recheck employee status and template count before committing.
    with SessionLocal() as db:
        employee = (
            db.query(Employee)
            .filter(
                Employee.id == employee_id,
                Employee.is_active.is_(True),
            )
            .first()
        )

        if employee is None:
            raise RuntimeError(
                "Employee was deactivated during enrollment."
            )

        active_count = (
            db.query(FaceTemplate)
            .filter(
                FaceTemplate.employee_id == employee.id,
                FaceTemplate.is_active.is_(True),
            )
            .count()
        )

        if active_count > 0:
            raise RuntimeError(
                "Active face templates appeared during enrollment. "
                "No new templates were saved."
            )

        try:
            for item in prepared_templates:
                db.add(
                    FaceTemplate(
                        employee_id=employee.id,
                        encrypted_embedding=item["encrypted_embedding"],
                        model_name="SFace",
                        model_version="2021dec",
                        vector_dimension=VECTOR_DIMENSION,
                        quality_score=item["quality_score"],
                        is_active=True,
                    )
                )

            db.commit()

        except Exception:
            db.rollback()
            raise

    print("\n========== FACE ENROLLMENT SUCCESS ==========")
    print(f"Employee: {employee_name}")
    print(f"Employee code: {employee_code}")
    print(f"Templates saved: {len(prepared_templates)}")
    print("Encryption: Fernet")
    print("Raw face images: Not saved.")
    print("Existing employee record: Reused.")
    print("\nEnrollment completed successfully.")


if __name__ == "__main__":
    try:
        enroll_existing_employee()
    except KeyboardInterrupt:
        print("\nEnrollment interrupted.")
    except Exception as exc:
        print(f"\nEnrollment failed: {exc}")