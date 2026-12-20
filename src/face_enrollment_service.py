import cv2
import numpy as np

from pathlib import Path
from datetime import datetime, timezone
from sqlalchemy import text

from src.database import SessionLocal, Employee, FaceTemplate
from src.security import get_fernet
from src.admin_audit_model import AdminAuditLog


ROOT = Path(__file__).resolve().parents[1]

YUNET_PATH = ROOT / "models" / "face_detection_yunet_2026may.onnx"
SFACE_PATH = ROOT / "models" / "face_recognition_sface_2021dec.onnx"

REQUIRED_SAMPLES = 5
VECTOR_DIMENSION = 128

# Provisional threshold based on the local tests so far.
DUPLICATE_MATCH_THRESHOLD = 0.50


def validate_models():
    for model_path in (YUNET_PATH, SFACE_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Required face model not found: {model_path}"
            )


class DuplicateFaceError(ValueError):
    """Raised when a face appears to match an existing employee."""


def normalize_feature(feature):
    vector = np.asarray(feature, dtype=np.float32).reshape(-1)

    if vector.size != VECTOR_DIMENSION:
        raise ValueError("Invalid SFace feature dimension.")

    if not np.isfinite(vector).all():
        raise ValueError("SFace feature contains invalid values.")

    norm = float(np.linalg.norm(vector))

    if norm <= 1e-8:
        raise ValueError("SFace feature vector is empty.")

    return vector / norm


def compare_with_registered_faces(
    feature,
    registered_templates,
    threshold=DUPLICATE_MATCH_THRESHOLD,
):
    """
    Compare a live SFace feature against all active employee templates.

    Returns:
        (matched_employee, best_similarity)

    A possible match at or above the threshold must block enrollment.
    """

    live_vector = normalize_feature(feature)

    best_employee = None
    best_score = -1.0

    for employee_id, employee in registered_templates.items():
        for stored_vector in employee["vectors"]:
            score = float(np.dot(live_vector, stored_vector))

            if score > best_score:
                best_score = score
                best_employee = {
                    "employee_id": employee_id,
                    "employee_code": employee["employee_code"],
                    "full_name": employee["full_name"],
                    "similarity": score,
                }

    if best_employee is None:
        return None, None

    if best_score >= threshold:
        return best_employee, best_score

    return None, best_score


def load_registered_face_templates(db, exclude_employee_id, cipher):
    """
    Load and decrypt active templates belonging to other active employees.

    Fail closed: if an existing template cannot be verified, enrollment stops.
    """

    records = (
        db.query(Employee, FaceTemplate)
        .join(
            FaceTemplate,
            FaceTemplate.employee_id == Employee.id,
        )
        .filter(
            Employee.is_active.is_(True),
            Employee.id != exclude_employee_id,
            FaceTemplate.is_active.is_(True),
        )
        .all()
    )

    templates = {}

    for employee, template in records:
        if template.vector_dimension != VECTOR_DIMENSION:
            raise RuntimeError(
                "An existing employee face template has an unsupported "
                "dimension. Enrollment is blocked for safety."
            )

        try:
            raw = cipher.decrypt(template.encrypted_embedding)
            vector = np.frombuffer(raw, dtype=np.float32)
            normalized = normalize_feature(vector)

        except Exception as exc:
            raise RuntimeError(
                "An existing encrypted face template could not be "
                "verified. Enrollment is blocked."
            ) from exc

        templates.setdefault(
            employee.id,
            {
                "employee_code": employee.employee_code,
                "full_name": employee.full_name,
                "vectors": [],
            },
        )["vectors"].append(normalized.copy())

    return templates


def collect_face_samples(registered_templates):
    """
    Open the camera and reject a possible known identity before capture.
    No raw frames or face images are written to disk.
    """

    for model_path in (YUNET_PATH, SFACE_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")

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

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Could not open the enrollment camera.")

    samples = []
    window_name = "SmartAttendanceAI - Face Identity Check"

    print("\nCamera started.")
    print("Checking the face against existing employees.")
    print("Press S to capture a sample only when no known match is found.")
    print("Press Q to cancel.")

    try:
        while len(samples) < REQUIRED_SAMPLES:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Could not read a camera frame.")

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            face_count = 0 if faces is None else len(faces)

            status_lines = []
            color = (0, 165, 255)
            valid_candidate = False

            if face_count == 0:
                status_lines = ["NO FACE DETECTED"]
                color = (0, 0, 255)

            elif face_count > 1:
                status_lines = [
                    "MULTIPLE FACES DETECTED",
                    "ONLY ONE PERSON ALLOWED",
                ]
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

            else:
                face = faces[0]
                x, y, w, h = face[:4].astype(int)
                detection_score = float(face[-1])

                if detection_score < 0.85 or w < 100 or h < 100:
                    status_lines = ["MOVE CLOSER - FACE QUALITY LOW"]
                    color = (0, 165, 255)

                else:
                    try:
                        aligned = recognizer.alignCrop(frame, face)
                        feature = recognizer.feature(aligned)

                        match, best_score = compare_with_registered_faces(
                            feature,
                            registered_templates,
                        )

                    except Exception as exc:
                        raise RuntimeError(
                            f"Face identity verification failed: {exc}"
                        ) from exc

                    if match is not None:
                        color = (0, 0, 255)

                        status_lines = [
                            "POSSIBLE EXISTING EMPLOYEE",
                            f"{match['full_name']} | {match['employee_code']}",
                            f"SIMILARITY: {match['similarity']:.3f}",
                            "ENROLLMENT BLOCKED",
                        ]

                        cv2.rectangle(
                            frame,
                            (x, y),
                            (x + w, y + h),
                            color,
                            3,
                        )

                        for index, line in enumerate(status_lines):
                            cv2.putText(
                                frame,
                                line,
                                (15, 30 + index * 28),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.62,
                                color,
                                2,
                            )

                        cv2.imshow(window_name, frame)
                        cv2.waitKey(1800)

                        raise DuplicateFaceError(
                            "Possible existing employee match: "
                            f"{match['full_name']} "
                            f"({match['employee_code']}), "
                            f"similarity={match['similarity']:.3f}. "
                            "Enrollment blocked. Verify the identity manually."
                        )

                    valid_candidate = True
                    color = (0, 180, 0)

                    if best_score is None:
                        status_lines = [
                            "NO REGISTERED FACE TEMPLATES",
                            "Press S to capture.",
                        ]
                    else:
                        status_lines = [
                            f"NO MATCH ABOVE {DUPLICATE_MATCH_THRESHOLD:.2f}",
                            f"BEST SIMILARITY: {best_score:.3f}",
                            "Press S to capture.",
                        ]

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + w, y + h),
                        color,
                        2,
                    )

            progress = f"Samples: {len(samples)}/{REQUIRED_SAMPLES}"

            cv2.putText(
                frame,
                progress,
                (15, height - 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            for index, line in enumerate(status_lines):
                cv2.putText(
                    frame,
                    line,
                    (15, 30 + index * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                raise RuntimeError("Face enrollment cancelled.")

            if key not in (ord("s"), ord("S")):
                continue

            if not valid_candidate or face_count != 1:
                print("[REJECTED] Face is not eligible for capture.")
                continue

            aligned = recognizer.alignCrop(frame, faces[0])
            feature = recognizer.feature(aligned)

            vector = np.asarray(feature, dtype=np.float32).reshape(-1)

            if vector.size != VECTOR_DIMENSION:
                print("[REJECTED] Invalid feature vector.")
                continue

            if not np.isfinite(vector).all():
                print("[REJECTED] Invalid feature values.")
                continue

            samples.append({
                "vector": vector.copy(),
                "quality": float(faces[0][-1]),
            })

            print(
                f"[OK] Sample {len(samples)}/{REQUIRED_SAMPLES} captured."
            )

    finally:
        camera.release()
        cv2.destroyAllWindows()

    return samples


def enroll_face_for_employee(
    employee_id: int,
    actor: dict,
    ip_address: str | None = None,
) -> dict:

    if actor.get("role") not in (
        "system_admin",
        "company_admin",
    ):
        raise PermissionError(
            "Employee management permission required."
        )

    cipher = get_fernet()

    # Initial employee validation and existing identity template loading.
    with SessionLocal() as db:
        employee = db.get(Employee, employee_id)

        if employee is None:
            raise ValueError("Employee not found.")

        if not employee.is_active:
            raise ValueError("Employee is inactive.")

        active_count = (
            db.query(FaceTemplate)
            .filter(
                FaceTemplate.employee_id == employee_id,
                FaceTemplate.is_active.is_(True),
            )
            .count()
        )

        if active_count:
            raise ValueError(
                "Employee already has active face templates."
            )

        employee_code = employee.employee_code
        employee_name = employee.full_name

        registered_templates = load_registered_face_templates(
            db,
            employee_id,
            cipher,
        )

    print("\n========== FACE IDENTITY VERIFICATION ==========")
    print(f"Target employee: {employee_name}")
    print(f"Target code: {employee_code}")
    print(
        f"Existing registered employees with active templates: "
        f"{len(registered_templates)}"
    )
    print(
        f"Provisional duplicate threshold: "
        f"{DUPLICATE_MATCH_THRESHOLD:.3f}"
    )

    validate_models()
    samples = collect_face_samples(registered_templates)

    if len(samples) != REQUIRED_SAMPLES:
        raise RuntimeError(
            f"Expected {REQUIRED_SAMPLES} samples; got {len(samples)}."
        )

    prepared = []

    for sample in samples:
        vector = np.asarray(
            sample["vector"],
            dtype=np.float32,
        ).reshape(-1)

        if vector.size != VECTOR_DIMENSION or not np.isfinite(vector).all():
            raise ValueError("Invalid SFace feature vector.")

        quality = float(sample["quality"])

        if not np.isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError("Invalid face quality score.")

        # Recheck all registered employees before saving.
        encrypted = cipher.encrypt(vector.tobytes())

        prepared.append({
            "vector": vector.copy(),
            "encrypted_embedding": encrypted,
            "quality_score": quality,
        })

    # Atomic final recheck and save.
    with SessionLocal() as db:
        try:
            db.execute(text("BEGIN IMMEDIATE"))

            employee = db.get(Employee, employee_id)

            if employee is None or not employee.is_active:
                raise ValueError(
                    "Employee was removed or deactivated during enrollment."
                )

            active_count = (
                db.query(FaceTemplate)
                .filter(
                    FaceTemplate.employee_id == employee_id,
                    FaceTemplate.is_active.is_(True),
                )
                .count()
            )

            if active_count:
                raise ValueError(
                    "Active face templates appeared during enrollment."
                )

            current_templates = load_registered_face_templates(
                db,
                employee_id,
                cipher,
            )

            for item in prepared:
                match, score = compare_with_registered_faces(
                    item["vector"],
                    current_templates,
                )

                if match is not None:
                    raise DuplicateFaceError(
                        "A possible duplicate was detected before saving: "
                        f"{match['full_name']} ({match['employee_code']}), "
                        f"similarity={score:.3f}. Enrollment blocked."
                    )

            for item in prepared:
                db.add(
                    FaceTemplate(
                        employee_id=employee_id,
                        encrypted_embedding=item["encrypted_embedding"],
                        model_name="SFace",
                        model_version="2021dec",
                        vector_dimension=VECTOR_DIMENSION,
                        quality_score=item["quality_score"],
                        is_active=True,
                    )
                )

            db.flush()

            db.add(
                AdminAuditLog(
                    actor_user_id=actor["id"],
                    actor_username=actor["username"],
                    actor_role=actor["role"],
                    target_user_id=None,
                    target_username=employee_code,
                    action="face_templates_enrolled",
                    entity_type="employee",
                    entity_id=str(employee_id),
                    details=(
                        f"Enrolled {len(prepared)} encrypted templates "
                        "after duplicate identity screening. "
                        "Raw face images not stored."
                    ),
                    ip_address=ip_address,
                    created_at_utc=datetime.now(timezone.utc),
                )
            )

            db.commit()

        except Exception:
            db.rollback()
            raise

    return {
        "employee_id": employee_id,
        "employee_code": employee_code,
        "full_name": employee_name,
        "templates_saved": len(prepared),
        "face_enrolled": True,
        "duplicate_screening": True,
    }