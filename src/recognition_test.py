import cv2
import numpy as np

from pathlib import Path

from src.database import SessionLocal, Employee, FaceTemplate
from src.security import get_fernet


ROOT = Path(__file__).resolve().parents[1]

YUNET_PATH = ROOT / "models" / "face_detection_yunet_2026may.onnx"
SFACE_PATH = ROOT / "models" / "face_recognition_sface_2021dec.onnx"

CAMERA_INDEX = 0

# Initial prototype threshold only.
# This must be calibrated using representative employee and non-employee samples.
MATCH_THRESHOLD = 0.50

MODEL_DIMENSION = 128


def load_employee_templates():
    cipher = get_fernet()
    templates = {}

    with SessionLocal() as db:
        records = (
            db.query(Employee, FaceTemplate)
            .join(FaceTemplate, FaceTemplate.employee_id == Employee.id)
            .filter(
                Employee.is_active.is_(True),
                FaceTemplate.is_active.is_(True),
            )
            .all()
        )

        for employee, template in records:
            if template.vector_dimension != MODEL_DIMENSION:
                print(
                    f"[SKIPPED] Unsupported template dimension: "
                    f"{employee.employee_code}"
                )
                continue

            try:
                raw = cipher.decrypt(template.encrypted_embedding)
                vector = np.frombuffer(raw, dtype=np.float32)

                if vector.size != MODEL_DIMENSION:
                    print(
                        f"[SKIPPED] Invalid template: "
                        f"{employee.employee_code}"
                    )
                    continue

                if not np.isfinite(vector).all():
                    continue

                norm = np.linalg.norm(vector)

                if norm <= 0:
                    continue

                vector = vector / norm

                templates.setdefault(
                    employee.id,
                    {
                        "employee_code": employee.employee_code,
                        "full_name": employee.full_name,
                        "vectors": [],
                    },
                )["vectors"].append(vector.copy())

            except Exception as exc:
                print(
                    f"[WARNING] Could not load template "
                    f"{template.id}: {exc}"
                )

    if not templates:
        raise RuntimeError("No valid active employee templates were found.")

    print("\n========== LOADED EMPLOYEE TEMPLATES ==========")

    for employee in templates.values():
        print(
            f"{employee['employee_code']} | "
            f"{employee['full_name']} | "
            f"{len(employee['vectors'])} templates"
        )

    return templates


def identify_employee(feature, templates):
    live_vector = np.asarray(feature, dtype=np.float32).reshape(-1)

    if live_vector.size != MODEL_DIMENSION:
        return None, 0.0, "INVALID"

    if not np.isfinite(live_vector).all():
        return None, 0.0, "INVALID"

    norm = np.linalg.norm(live_vector)

    if norm <= 0:
        return None, 0.0, "INVALID"

    live_vector = live_vector / norm

    candidates = []

    for employee_id, employee in templates.items():
        scores = [
            float(np.dot(live_vector, stored_vector))
            for stored_vector in employee["vectors"]
        ]

        if scores:
            candidates.append(
                (max(scores), employee_id, employee)
            )

    candidates.sort(key=lambda item: item[0], reverse=True)

    if not candidates:
        return None, 0.0, "UNKNOWN"

    best_score, employee_id, employee = candidates[0]

    if best_score < MATCH_THRESHOLD:
        return None, best_score, "UNKNOWN"

    # Avoid making a decision when two different employees
    # have nearly identical matching scores.
    if len(candidates) > 1:
        second_score = candidates[1][0]

        if best_score - second_score < 0.05:
            return None, best_score, "AMBIGUOUS"

    return employee, best_score, "MATCH"


def run_recognition():
    for path in (YUNET_PATH, SFACE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Model not found: {path}")

    templates = load_employee_templates()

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
        raise RuntimeError("Could not open camera.")

    print("\nCamera started.")
    print("Recognition is reading encrypted templates from the database.")
    print("Press Q to exit.")

    window_name = "SmartAttendanceAI - Database Recognition"

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Could not read camera frame.")

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            status = "NO FACE"
            color = (0, 0, 255)

            if faces is not None and len(faces) == 1:
                face = faces[0]

                x, y, w, h = face[:4].astype(int)

                if float(face[-1]) >= 0.85 and w >= 100 and h >= 100:
                    aligned = recognizer.alignCrop(frame, face)
                    feature = recognizer.feature(aligned)

                    employee, score, result = identify_employee(
                        feature,
                        templates,
                    )

                    if result == "MATCH":
                        status = (
                            f"{employee['full_name']} "
                            f"| {score:.3f}"
                        )
                        color = (0, 255, 0)

                    elif result == "AMBIGUOUS":
                        status = f"AMBIGUOUS | {score:.3f}"
                        color = (0, 165, 255)

                    elif result == "UNKNOWN":
                        status = f"UNKNOWN | {score:.3f}"
                        color = (0, 0, 255)

                    else:
                        status = "INVALID FACE FEATURE"

                else:
                    status = "MOVE CLOSER"
                    color = (0, 165, 255)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2,
                )

            elif faces is not None and len(faces) > 1:
                status = "MULTIPLE FACES"
                color = (0, 165, 255)

                for face in faces:
                    x, y, w, h = face[:4].astype(int)
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + w, y + h),
                        color,
                        2,
                    )

            cv2.putText(
                frame,
                status,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )

            cv2.putText(
                frame,
                "DATABASE RECOGNITION TEST - Q: EXIT",
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nRecognition test finished.")
    print("No attendance events were created.")


if __name__ == "__main__":
    try:
        run_recognition()
    except KeyboardInterrupt:
        print("\nRecognition interrupted.")
    except Exception as exc:
        print(f"\nRecognition failed: {exc}")