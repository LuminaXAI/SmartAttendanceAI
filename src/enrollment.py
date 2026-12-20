import cv2
import numpy as np

from pathlib import Path

from sqlalchemy.exc import IntegrityError

from src.database import (
    SessionLocal,
    Employee,
    FaceTemplate,
)
from src.security import get_fernet


ROOT = Path(__file__).resolve().parents[1]

YUNET_PATH = ROOT / "models" / "face_detection_yunet_2026may.onnx"
SFACE_PATH = ROOT / "models" / "face_recognition_sface_2021dec.onnx"

REQUIRED_SAMPLES = 5
CAMERA_INDEX = 0


def validate_models():
    for path in (YUNET_PATH, SFACE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")


def collect_face_samples():
    detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.85,
        0.3,
        5000,
    )

    recognizer = cv2.FaceRecognizerSF.create(
        str(SFACE_PATH),
        "",
    )

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Could not open the camera.")

    samples = []
    status = "Look at the camera. Press S to capture a sample."
    window_name = "SmartAttendanceAI - Employee Enrollment"

    print("\nCamera started.")
    print("Press S to capture a face sample.")
    print("Press Q to cancel enrollment.")
    print("Capture five samples with slight changes in face angle.")

    try:
        while len(samples) < REQUIRED_SAMPLES:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Failed to read a camera frame.")

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            face_count = 0 if faces is None else len(faces)

            if face_count == 1:
                face = faces[0]
                x, y, w, h = face[:4].astype(int)
                detection_score = float(face[-1])

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2,
                )

                if detection_score >= 0.85 and w >= 100 and h >= 100:
                    status = "One face detected. Press S to capture."
                else:
                    status = "Move closer and face the camera."

            elif face_count == 0:
                status = "No face detected."

            else:
                status = "Multiple faces detected. Only one person is allowed."

            cv2.putText(
                frame,
                status,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

            progress = f"Samples: {len(samples)}/{REQUIRED_SAMPLES}"

            cv2.putText(
                frame,
                progress,
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                raise RuntimeError("Enrollment cancelled.")

            if key not in (ord("s"), ord("S")):
                continue

            if face_count != 1:
                print("[REJECTED] Exactly one face must be visible.")
                continue

            face = faces[0]
            x, y, w, h = face[:4]

            if float(face[-1]) < 0.85 or w < 100 or h < 100:
                print("[REJECTED] Face quality is insufficient.")
                continue

            try:
                aligned_face = recognizer.alignCrop(frame, face)
                feature = recognizer.feature(aligned_face)
            except cv2.error as exc:
                print(f"[REJECTED] Could not process face: {exc}")
                continue

            vector = np.asarray(feature, dtype=np.float32).reshape(-1)

            if vector.size != 128 or not np.isfinite(vector).all():
                print("[REJECTED] Invalid SFace feature vector.")
                continue

            samples.append({
                "vector": vector.copy(),
                "quality": float(face[-1]),
            })

            print(
                f"[OK] Sample {len(samples)}/{REQUIRED_SAMPLES} captured."
            )

    finally:
        camera.release()
        cv2.destroyAllWindows()

    return samples


def enroll_employee():
    validate_models()

    print("\n========== EMPLOYEE ENROLLMENT ==========\n")

    employee_code = input("Employee code: ").strip()
    full_name = input("Full name: ").strip()
    department = input("Department (optional): ").strip() or None

    if not employee_code or not full_name:
        raise ValueError("Employee code and full name are required.")

    if len(employee_code) > 32:
        raise ValueError("Employee code must not exceed 32 characters.")

    if len(full_name) > 120:
        raise ValueError("Full name must not exceed 120 characters.")

    if department and len(department) > 100:
        raise ValueError("Department must not exceed 100 characters.")

    with SessionLocal() as db:
        existing = (
            db.query(Employee)
            .filter(Employee.employee_code == employee_code)
            .first()
        )

        if existing:
            raise ValueError("This employee code is already registered.")

    print(
        "\nBefore enrollment, verify that the employee has received "
        "appropriate notice and that the organization has established "
        "a valid legal basis and authorization for biometric processing."
    )

    confirmation = input(
        "\nType YES to confirm authorization for this enrollment: "
    )

    if confirmation != "YES":
        raise RuntimeError("Enrollment was not authorized.")

    samples = collect_face_samples()

    cipher = get_fernet()

    with SessionLocal() as db:
        try:
            employee = Employee(
                employee_code=employee_code,
                full_name=full_name,
                department=department,
                is_active=True,
            )

            db.add(employee)
            db.flush()

            for sample in samples:
                vector_bytes = sample["vector"].tobytes()
                encrypted_vector = cipher.encrypt(vector_bytes)

                template = FaceTemplate(
                    employee_id=employee.id,
                    encrypted_embedding=encrypted_vector,
                    model_name="SFace",
                    model_version="2021dec",
                    vector_dimension=128,
                    quality_score=sample["quality"],
                    is_active=True,
                )

                db.add(template)

            db.commit()

            print("\n========== ENROLLMENT SUCCESS ==========")
            print(f"Employee ID: {employee.id}")
            print(f"Employee code: {employee.employee_code}")
            print(f"Face templates stored: {len(samples)}")
            print("Raw face images were not saved.")

        except Exception:
            db.rollback()
            raise


if __name__ == "__main__":
    try:
        enroll_employee()
    except KeyboardInterrupt:
        print("\nEnrollment interrupted.")
    except IntegrityError:
        print("\nEnrollment failed: duplicate employee code.")
    except Exception as exc:
        print(f"\nEnrollment failed: {exc}")