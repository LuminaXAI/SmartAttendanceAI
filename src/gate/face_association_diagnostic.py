from pathlib import Path
import time

import cv2
import numpy as np

from src.recognition_test import YUNET_PATH
from src.gate.gate_config import GateConfig
from src.gate.person_detector import PersonDetector
from src.gate.face_track_association import FaceTrackAssociation


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "gates" / "main_entrance.json"
PERSON_MODEL = ROOT / "models" / "person_detection_mediapipe_2023mar.onnx"


def prepare_person_detections(results, width, height, threshold):
    # Same filtering and clipping used by identity_camera_test.py.
    valid = []

    for detection in results:
        row = np.asarray(detection, dtype=np.float32).copy()

        if not np.isfinite(row).all():
            continue

        x1, y1, x2, y2 = map(float, row[:4])

        if float(row[12]) < threshold:
            continue

        x1 = max(0.0, min(float(width - 1), x1))
        y1 = max(0.0, min(float(height - 1), y1))
        x2 = max(0.0, min(float(width - 1), x2))
        y2 = max(0.0, min(float(height - 1), y2))

        if x2 - x1 < 12 or y2 - y1 < 30:
            continue

        row[:4] = [x1, y1, x2, y2]
        valid.append(row)

    if not valid:
        return np.empty((0, 13), dtype=np.float32)

    return np.stack(valid).astype(np.float32)


def inspect_pair(face, person, association):
    fx, fy, fw, fh = map(float, face[:4])
    px1, py1, px2, py2 = map(float, person.bbox)
    confidence = float(face[14])

    face_x2 = fx + fw
    face_y2 = fy + fh

    person_width = px2 - px1
    person_height = py2 - py1

    if fw <= 0 or fh <= 0 or person_width <= 0 or person_height <= 0:
        return None

    center_x = (fx + face_x2) / 2
    center_y = (fy + face_y2) / 2

    horizontal = (center_x - px1) / person_width
    vertical = (center_y - py1) / person_height

    ix1 = max(fx, px1)
    iy1 = max(fy, py1)
    ix2 = min(face_x2, px2)
    iy2 = min(face_y2, py2)

    intersection = (
        max(0.0, ix2 - ix1) *
        max(0.0, iy2 - iy1)
    )

    coverage = intersection / (fw * fh)

    checks = {
        "confidence": confidence >= association.min_face_confidence,
        "coverage": coverage >= association.min_face_coverage,
        "horizontal": (
            association.min_horizontal_ratio
            <= horizontal
            <= association.max_horizontal_ratio
        ),
        "vertical": (
            association.min_vertical_ratio
            <= vertical
            <= association.max_vertical_ratio
        ),
    }

    reasons = []

    if not checks["confidence"]:
        reasons.append("FACE_CONFIDENCE_LOW")

    if not checks["coverage"]:
        reasons.append("FACE_COVERAGE_LOW")

    if not checks["horizontal"]:
        reasons.append("HORIZONTAL_OUT_OF_RANGE")

    if not checks["vertical"]:
        reasons.append("VERTICAL_OUT_OF_RANGE")

    return {
        "confidence": confidence,
        "coverage": coverage,
        "horizontal": horizontal,
        "vertical": vertical,
        "checks": checks,
        "reasons": reasons,
        "accepted": all(checks.values()),
    }


def draw_text(frame, text, position, color=(255, 255, 255), scale=0.48):
    cv2.putText(
        frame,
        str(text)[:100],
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def main():
    print("\n========== FACE / TRACK ASSOCIATION DIAGNOSTIC ==========")
    print("Project:", ROOT)
    print("Configuration:", CONFIG_PATH)

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)

    if not PERSON_MODEL.is_file():
        raise FileNotFoundError(PERSON_MODEL)

    if not Path(YUNET_PATH).is_file():
        raise FileNotFoundError(YUNET_PATH)

    config = GateConfig.load(CONFIG_PATH)

    print("\n[1/4] Initializing person detector...")

    person_detector = PersonDetector(
        model_path=PERSON_MODEL,
        score_threshold=config.person_score_threshold,
        nms_threshold=0.30,
    )

    print("[2/4] Initializing person tracker...")
    tracker = config.build_person_tracker()

    print("[3/4] Initializing YuNet...")

    face_detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.85,
        0.30,
        5000,
    )

    print("[4/4] Initializing face-to-track association...")

    association = FaceTrackAssociation(
        min_face_confidence=0.85,
    )

    camera_backend = (
        cv2.CAP_DSHOW
        if isinstance(config.camera_source, int)
        else cv2.CAP_ANY
    )

    camera = cv2.VideoCapture(
        config.camera_source,
        camera_backend,
    )

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera: {config.camera_source}"
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    print("\nCamera started.")
    print("Stand facing the camera with your upper body visible.")
    print("Console diagnostics are printed about once per second.")
    print("No recognition, database access, attendance writes or image saving.")
    print("Press Q to exit.\n")

    last_report = 0.0

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Camera frame unavailable.")

            now = time.monotonic()
            height, width = frame.shape[:2]

            # Person detection and filtering exactly as identity test.
            raw_people = person_detector.infer(frame)

            detections = prepare_person_detections(
                raw_people,
                width,
                height,
                config.person_score_threshold,
            )

            persons = tracker.update(
                detections,
                timestamp=now,
            )

            # Face detection exactly as identity test.
            face_detector.setInputSize((width, height))
            _, faces = face_detector.detect(frame)

            if faces is None:
                faces = np.empty((0, 15), dtype=np.float32)

            # Run the real association implementation.
            batch = association.associate(persons, faces)

            geometric_candidates = {}

            for face_index, face in enumerate(faces):
                geometric_candidates[face_index] = []

                for person in persons:
                    result = inspect_pair(face, person, association)

                    if result is not None and result["accepted"]:
                        geometric_candidates[face_index].append(
                            person.track_id
                        )

            matched = {
                item.face_index: item.track_id
                for item in batch.matches
            }

            ambiguous_faces = set(batch.ambiguous_face_indices)

            # Draw person boxes.
            display = frame.copy()

            for person in persons:
                x1, y1, x2, y2 = map(
                    int,
                    map(round, person.bbox),
                )

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    (255, 180, 0),
                    2,
                )

                draw_text(
                    display,
                    f"TRACK {person.track_id} | DET {person.confidence:.2f}",
                    (x1, max(20, y1 - 8)),
                    (255, 180, 0),
                )

            # Draw face boxes according to actual association result.
            for face_index, face in enumerate(faces):
                x, y, fw, fh = map(int, map(round, face[:4]))

                if face_index in matched:
                    color = (0, 255, 0)
                    status = f"MATCH TRACK {matched[face_index]}"
                elif face_index in ambiguous_faces:
                    color = (0, 165, 255)
                    status = "AMBIGUOUS"
                else:
                    color = (0, 0, 255)
                    status = "UNMATCHED"

                cv2.rectangle(
                    display,
                    (x, y),
                    (x + fw, y + fh),
                    color,
                    2,
                )

                geo = geometric_candidates.get(face_index, [])
                draw_text(
                    display,
                    f"FACE {face_index} {status} GEO:{geo}",
                    (x, max(20, y - 8)),
                    color,
                )

            draw_text(
                display,
                f"PEOPLE:{len(persons)} FACES:{len(faces)} "
                f"MATCHES:{len(batch.matches)} "
                f"AMBIGUOUS:{len(batch.ambiguous_face_indices)}",
                (10, 25),
            )

            draw_text(
                display,
                "Q = EXIT | DIAGNOSTIC ONLY - NO ATTENDANCE",
                (10, height - 15),
                (0, 255, 255),
                0.45,
            )

            cv2.imshow("Face Track Association Diagnostic", display)

            # Report detailed measurements once per second.
            if now - last_report >= 1.0:
                last_report = now

                print("\n" + "=" * 65)
                print(
                    f"PEOPLE={len(persons)} | FACES={len(faces)} | "
                    f"MATCHES={len(batch.matches)}"
                )

                if len(faces) == 0:
                    print("NO FACE DETECTED")

                if len(persons) == 0:
                    print("NO ACTIVE PERSON TRACKS")

                for face_index, face in enumerate(faces):
                    fx, fy, fw, fh = map(float, face[:4])
                    confidence = float(face[14])

                    print(
                        f"\nFACE {face_index}: "
                        f"bbox=({fx:.1f}, {fy:.1f}, "
                        f"{fx + fw:.1f}, {fy + fh:.1f}) "
                        f"confidence={confidence:.3f}"
                    )

                    if not persons:
                        print("  RESULT: NO PERSON TRACK TO COMPARE")
                        continue

                    for person in persons:
                        result = inspect_pair(
                            face,
                            person,
                            association,
                        )

                        print(
                            f"\n  TRACK {person.track_id}: "
                            f"body={tuple(round(v, 1) for v in person.bbox)}"
                        )

                        if result is None:
                            print("    INVALID BOX GEOMETRY")
                            continue

                        checks = result["checks"]

                        print(
                            f"    coverage={result['coverage']:.3f} "
                            f"(required >= {association.min_face_coverage:.2f})"
                        )

                        print(
                            f"    horizontal={result['horizontal']:.3f} "
                            f"(allowed {association.min_horizontal_ratio:.2f}"
                            f"-{association.max_horizontal_ratio:.2f})"
                        )

                        print(
                            f"    vertical={result['vertical']:.3f} "
                            f"(allowed {association.min_vertical_ratio:.2f}"
                            f"-{association.max_vertical_ratio:.2f})"
                        )

                        print(
                            f"    confidence={result['confidence']:.3f} "
                            f"(required >= {association.min_face_confidence:.2f})"
                        )

                        print(
                            "    checks:",
                            {
                                name: ("PASS" if passed else "FAIL")
                                for name, passed in checks.items()
                            },
                        )

                        if result["reasons"]:
                            print("    FAILED:", ", ".join(result["reasons"]))

                        print(
                            "    RESULT:",
                            "GEOMETRIC CANDIDATE"
                            if result["accepted"]
                            else "REJECTED",
                        )

                    print(
                        "\n  GEOMETRIC CANDIDATE TRACKS:",
                        geometric_candidates.get(face_index, []),
                    )

                    if face_index in matched:
                        print("  ACTUAL ASSOCIATION: MATCHED")
                    elif face_index in ambiguous_faces:
                        print("  ACTUAL ASSOCIATION: AMBIGUOUS")
                    else:
                        print("  ACTUAL ASSOCIATION: UNMATCHED")

                print("\nBATCH SUMMARY:")
                print("  Matches:", batch.matches)
                print("  Ambiguous faces:", batch.ambiguous_face_indices)
                print("  Ambiguous tracks:", batch.ambiguous_track_ids)
                print("  Unmatched faces:", batch.unmatched_face_indices)
                print("  Unmatched tracks:", batch.unmatched_track_ids)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == ord("Q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nDiagnostic stopped.")
    print("No attendance records were created.")
    print("No camera frames were saved.")


if __name__ == "__main__":
    main()
