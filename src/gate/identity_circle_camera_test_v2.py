from pathlib import Path
import math
import time

import cv2
import numpy as np

from src.recognition_test import (
    YUNET_PATH,
    SFACE_PATH,
    load_employee_templates,
    identify_employee,
)

from src.gate.gate_config import GateConfig
from src.gate.person_detector import PersonDetector
from src.gate.identity_stabilizer import TrackIdentityStabilizer
from src.gate.upper_body_circle_association import (
    UpperBodyCircleAssociator,
    make_upper_body_circle,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "gates" / "main_entrance.json"
PERSON_MODEL = ROOT / "models" / "person_detection_mediapipe_2023mar.onnx"

IDENTITY_WINDOW = 7
IDENTITY_REQUIRED = 5

MIN_FACE_CONFIDENCE = 0.85
MAX_CENTER_DISTANCE_RATIO = 0.45
MIN_FACE_HEIGHT_RATIO = 0.18
MAX_FACE_HEIGHT_RATIO = 0.85


def draw_text(frame, message, position, color=(255, 255, 255), scale=0.48):
    cv2.putText(
        frame,
        str(message)[:105],
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def prepare_person_detections(results, width, height, threshold):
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


def map_tracks_to_detections(persons, detections):
    """
    A current TrackedPerson should retain the bounding box
    of its matched current-frame detection.

    Refuse non-unique or inexact mappings.
    """
    result = {}

    for person in persons:
        person_box = np.asarray(person.bbox, dtype=np.float32)

        matches = []

        for index, row in enumerate(detections):
            if np.allclose(
                person_box,
                row[:4],
                rtol=0.0,
                atol=0.01,
            ):
                matches.append(index)

        if len(matches) == 1:
            result[person.track_id] = detections[matches[0]]

    return result


def upper_circle_from_row(row, frame_width, frame_height):
    values = np.asarray(row[4:12], dtype=np.float64)

    if values.shape != (8,) or not np.isfinite(values).all():
        return None

    points = values.reshape(4, 2)

    shoulder = points[2]
    upper_body = points[3]

    radius = float(np.linalg.norm(shoulder - upper_body))

    if not math.isfinite(radius):
        return None

    frame_diagonal = math.hypot(frame_width, frame_height)

    if radius < 20.0 or radius > 0.90 * frame_diagonal:
        return None

    return {
        "center": shoulder,
        "radius": radius,
    }


def evaluate_pair(face, circle):
    x, y, width, height = map(float, face[:4])
    confidence = float(face[14])

    if width <= 0 or height <= 0:
        return None

    face_center = np.array(
        [x + width / 2.0, y + height / 2.0],
        dtype=np.float64,
    )

    distance = float(
        np.linalg.norm(face_center - circle["center"])
    )

    radius = circle["radius"]

    if radius <= 0:
        return None

    distance_ratio = distance / radius
    face_height_ratio = height / radius

    checks = {
        "face_confidence": confidence >= MIN_FACE_CONFIDENCE,
        "center_distance": (
            distance_ratio <= MAX_CENTER_DISTANCE_RATIO
        ),
        "face_scale": (
            MIN_FACE_HEIGHT_RATIO
            <= face_height_ratio
            <= MAX_FACE_HEIGHT_RATIO
        ),
    }

    return {
        "confidence": confidence,
        "distance_ratio": distance_ratio,
        "face_height_ratio": face_height_ratio,
        "checks": checks,
        "candidate": all(checks.values()),
    }


def build_association(persons, circles, faces):
    face_candidates = {
        index: []
        for index in range(len(faces))
    }

    track_candidates = {
        person.track_id: []
        for person in persons
    }

    measurements = {}

    for face_index, face in enumerate(faces):
        for track_id, circle in circles.items():
            result = evaluate_pair(face, circle)

            measurements[(face_index, track_id)] = result

            if result is not None and result["candidate"]:
                face_candidates[face_index].append(track_id)
                track_candidates[track_id].append(face_index)

    ambiguous_faces = set()
    ambiguous_tracks = set()

    for face_index, track_ids in face_candidates.items():
        if len(track_ids) > 1:
            ambiguous_faces.add(face_index)
            ambiguous_tracks.update(track_ids)

    for track_id, face_indices in track_candidates.items():
        if len(face_indices) > 1:
            ambiguous_tracks.add(track_id)
            ambiguous_faces.update(face_indices)

    matches_by_track = {}

    for face_index, track_ids in face_candidates.items():
        if face_index in ambiguous_faces:
            continue

        if len(track_ids) != 1:
            continue

        track_id = track_ids[0]

        if track_id in ambiguous_tracks:
            continue

        if len(track_candidates[track_id]) != 1:
            continue

        matches_by_track[track_id] = face_index

    return (
        matches_by_track,
        ambiguous_faces,
        ambiguous_tracks,
        measurements,
    )


def run_sface(recognizer, frame, face, templates):
    try:
        aligned = recognizer.alignCrop(
            frame,
            face.astype(np.float32),
        )

        if aligned is None or aligned.size == 0:
            return None, 0.0, "INVALID"

        feature = recognizer.feature(aligned)

        if feature is None:
            return None, 0.0, "INVALID"

        employee, score, result = identify_employee(
            feature,
            templates,
        )

        if result != "MATCH":
            return None, float(score), result

        observation_employee = {
            "employee_code": employee["employee_code"],
            "full_name": employee["full_name"],
        }

        return observation_employee, float(score), "MATCH"

    except Exception as exc:
        print(f"[SFACE ERROR] {exc}")
        return None, 0.0, "INVALID"


def identity_label(decision):
    if decision is None:
        return "NO IDENTITY"

    if decision.status == "IDENTITY_STABLE":
        return (
            f"{decision.employee_code} "
            f"| {decision.similarity:.3f}"
        )

    if decision.status == "IDENTITY_PENDING":
        return (
            f"PENDING "
            f"{decision.matching_observations}/{IDENTITY_REQUIRED}"
        )

    return decision.status


def main():
    print("\n========== SFACE / CIRCLE IDENTITY CAMERA TEST ==========")
    print("Configuration:", CONFIG_PATH)

    config = GateConfig.load(CONFIG_PATH)

    print("\n[1/6] Initializing person detector...")

    detector = PersonDetector(
        model_path=PERSON_MODEL,
        score_threshold=config.person_score_threshold,
        nms_threshold=0.30,
    )

    print("[2/6] Initializing person tracker...")
    tracker = config.build_person_tracker()

    print("[3/6] Initializing YuNet...")

    face_detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.85,
        0.30,
        5000,
    )

    print("[4/6] Initializing SFace...")

    recognizer = cv2.FaceRecognizerSF.create(
        str(SFACE_PATH),
        "",
    )

    print("[5/6] Loading encrypted employee templates...")

    templates = load_employee_templates()

    employee_count = len(templates)
    vector_count = sum(
        len(item["vectors"])
        for item in templates.values()
    )

    print("Employees loaded:", employee_count)
    print("Face templates loaded:", vector_count)

    for employee in templates.values():
        print(
            f"  {employee['employee_code']} | "
            f"{employee['full_name']} | "
            f"{len(employee['vectors'])} templates"
        )

    if not templates:
        raise RuntimeError(
            "No active employee templates were loaded."
        )

    print("[6/6] Initializing identity stabilization...")

    stabilizer = TrackIdentityStabilizer(
        window_size=IDENTITY_WINDOW,
        min_consistent=IDENTITY_REQUIRED,
        min_winner_margin=2,
    )

    circle_associator = UpperBodyCircleAssociator(
        min_face_confidence=MIN_FACE_CONFIDENCE,
        max_center_distance_ratio=MAX_CENTER_DISTANCE_RATIO,
        min_face_height_ratio=MIN_FACE_HEIGHT_RATIO,
        max_face_height_ratio=MAX_FACE_HEIGHT_RATIO,
    )

    backend = (
        cv2.CAP_DSHOW
        if isinstance(config.camera_source, int)
        else cv2.CAP_ANY
    )

    camera = cv2.VideoCapture(config.camera_source, backend)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera: {config.camera_source}"
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        config.frame_width,
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        config.frame_height,
    )

    decisions = {}
    previous_statuses = {}

    previous_time = None
    fps = 0.0
    last_report = 0.0

    print("\nCamera started.")
    print("Association: UpperBodyCircleAssociator module.")
    print("Identity stabilization: 5 MATCH observations in 7.")
    print("SFace threshold: existing project setting.")
    print("Attendance recording: DISABLED.")
    print("Database writes: NONE.")
    print("\nR = Reset tracking and identity history")
    print("Q = Exit")

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Camera frame unavailable.")

            now = time.monotonic()
            height, width = frame.shape[:2]

            if previous_time is not None:
                elapsed = now - previous_time

                if elapsed > 0:
                    current_fps = 1.0 / elapsed
                    fps = (
                        current_fps
                        if fps == 0
                        else 0.85 * fps + 0.15 * current_fps
                    )

            previous_time = now

            # 1. Detect and filter persons.
            raw_people = detector.infer(frame)

            detections = prepare_person_detections(
                raw_people,
                width,
                height,
                config.person_score_threshold,
            )

            # 2. Assign transient Track IDs.
            persons = tracker.update(
                detections,
                timestamp=now,
            )

            for removed_id in tracker.last_removed_ids:
                stabilizer.forget(removed_id)
                decisions.pop(removed_id, None)
                previous_statuses.pop(removed_id, None)

            # 3. Map current tracks to their detector landmarks.
            rows_by_track = map_tracks_to_detections(
                persons,
                detections,
            )

            circles_by_track = {}
            circles = {}

            for person in persons:
                row = rows_by_track.get(person.track_id)

                if row is None:
                    continue

                circle = make_upper_body_circle(
                    person.track_id,
                    row,
                    width,
                    height,
                )

                if circle is not None:
                    circles_by_track[person.track_id] = circle

                    # Keep a small display adapter for the existing UI.
                    circles[person.track_id] = {
                        "center": circle.center,
                        "radius": circle.radius,
                    }

            # 4. Detect faces with YuNet.
            face_detector.setInputSize((width, height))
            _, faces = face_detector.detect(frame)

            if faces is None:
                faces = np.empty((0, 15), dtype=np.float32)

            # 5. Use the independently tested one-to-one associator.
            association_batch = circle_associator.associate(
                persons,
                circles_by_track,
                faces,
            )

            matches_by_track = {
                item.track_id: item.face_index
                for item in association_batch.matches
            }

            ambiguous_faces = set(
                association_batch.ambiguous_face_indices
            )

            ambiguous_tracks = set(
                association_batch.ambiguous_track_ids
            )

            measurements = {
                (item.face_index, item.track_id): {
                    "confidence": item.face_confidence,
                    "distance_ratio": item.distance_ratio,
                    "face_height_ratio": item.face_height_ratio,
                    "candidate": True,
                }
                for item in association_batch.matches
            }

            # 6. Obtain raw SFace results before stabilization.
            raw_identity_results = {}

            for person in persons:
                track_id = person.track_id

                if track_id in ambiguous_tracks:
                    raw_identity_results[track_id] = (
                        "AMBIGUOUS",
                        None,
                        None,
                    )
                    continue

                if track_id not in matches_by_track:
                    raw_identity_results[track_id] = (
                        "NO_ASSOCIATION",
                        None,
                        None,
                    )
                    continue

                face_index = matches_by_track[track_id]
                face = faces[face_index]

                employee, score, result = run_sface(
                    recognizer,
                    frame,
                    face,
                    templates,
                )

                raw_identity_results[track_id] = (
                    result,
                    employee,
                    score,
                )

            # One employee cannot be assigned to two simultaneous tracks.
            employee_tracks = {}

            for track_id, (result, employee, score) in raw_identity_results.items():
                if result == "MATCH" and employee is not None:
                    code = employee["employee_code"]
                    employee_tracks.setdefault(code, []).append(track_id)

            duplicated_tracks = set()

            for code, track_ids in employee_tracks.items():
                if len(track_ids) > 1:
                    duplicated_tracks.update(track_ids)

                    print(
                        f"[DUPLICATE IDENTITY] {code} "
                        f"appeared on tracks {track_ids}; rejecting."
                    )

            for track_id in duplicated_tracks:
                raw_identity_results[track_id] = (
                    "AMBIGUOUS",
                    None,
                    None,
                )

            # 7. Stabilize one identity per Track ID.
            current_decisions = {}

            for person in persons:
                track_id = person.track_id

                result, employee, score = raw_identity_results.get(
                    track_id,
                    ("NO_ASSOCIATION", None, None),
                )

                if result == "MATCH":
                    decision = stabilizer.observe(
                        track_id,
                        result="MATCH",
                        employee=employee,
                        similarity=score,
                    )
                else:
                    decision = stabilizer.observe(
                        track_id,
                        result=result,
                    )

                current_decisions[track_id] = decision
                decisions[track_id] = decision

                if previous_statuses.get(track_id) != decision.status:
                    print(
                        f"[IDENTITY] Track {track_id}: "
                        f"{decision.status}"
                        + (
                            f" | {decision.employee_code}"
                            if decision.status == "IDENTITY_STABLE"
                            else ""
                        )
                    )

                    previous_statuses[track_id] = decision.status

            # 8. Draw tracks and circle geometry.
            display = frame.copy()

            for person in persons:
                track_id = person.track_id
                decision = current_decisions.get(track_id)

                x1, y1, x2, y2 = map(
                    int,
                    map(round, person.bbox),
                )

                if decision is not None and decision.status == "IDENTITY_STABLE":
                    color = (0, 200, 0)
                elif decision is not None and decision.status == "AMBIGUOUS":
                    color = (0, 165, 255)
                else:
                    color = (0, 200, 255)

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

                label = (
                    f"TRACK {track_id} | "
                    f"{identity_label(decision)}"
                )

                draw_text(
                    display,
                    label,
                    (x1, max(18, y1 - 8)),
                    color,
                    0.44,
                )

                circle = circles.get(track_id)

                if circle is not None:
                    center = tuple(
                        map(int, np.round(circle["center"]))
                    )

                    cv2.circle(
                        display,
                        center,
                        int(round(circle["radius"])),
                        (0, 255, 255),
                        2,
                    )

            # 9. Draw face association state.
            for face_index, face in enumerate(faces):
                x, y, fw, fh = map(int, np.round(face[:4]))

                track_id = next(
                    (
                        tid
                        for tid, index in matches_by_track.items()
                        if index == face_index
                    ),
                    None,
                )

                if track_id is None and face_index in ambiguous_faces:
                    color = (0, 165, 255)
                    label = f"FACE {face_index} AMBIGUOUS"

                elif track_id is None:
                    color = (0, 0, 255)
                    label = f"FACE {face_index} UNASSOCIATED"

                else:
                    decision = current_decisions.get(track_id)

                    if (
                        decision is not None
                        and decision.status == "IDENTITY_STABLE"
                    ):
                        color = (0, 255, 0)
                    else:
                        color = (0, 200, 255)

                    label = f"FACE {face_index} -> TRACK {track_id}"

                cv2.rectangle(
                    display,
                    (x, y),
                    (x + fw, y + fh),
                    color,
                    2,
                )

                draw_text(
                    display,
                    label,
                    (x, max(18, y - 8)),
                    color,
                    0.43,
                )

            stable_count = sum(
                decision.status == "IDENTITY_STABLE"
                for decision in current_decisions.values()
            )

            draw_text(
                display,
                f"TRACKS:{len(persons)} FACES:{len(faces)} "
                f"ASSOCIATED:{len(matches_by_track)} "
                f"STABLE:{stable_count} FPS:{fps:.1f}",
                (10, 25),
                (255, 255, 255),
            )

            draw_text(
                display,
                "SFACE IDENTITY TEST | ATTENDANCE DISABLED",
                (10, height - 15),
                (0, 255, 255),
                0.43,
            )

            cv2.imshow(
                "SmartAttendanceAI - Circle + SFace Identity",
                display,
            )

            # 10. Print concise measurements once per second.
            if now - last_report >= 1.0:
                last_report = now

                print("\n" + "=" * 65)
                print(
                    f"TRACKS={len(persons)} "
                    f"FACES={len(faces)} "
                    f"ASSOCIATED={len(matches_by_track)} "
                    f"STABLE={stable_count}"
                )

                for person in persons:
                    track_id = person.track_id
                    decision = current_decisions.get(track_id)

                    face_index = matches_by_track.get(track_id)
                    circle = circles.get(track_id)

                    print(
                        f"\nTRACK {track_id}: "
                        f"status={decision.status if decision else 'NONE'}"
                    )

                    if circle is not None:
                        print(
                            "  Upper circle:",
                            f"center=({circle['center'][0]:.1f},"
                            f"{circle['center'][1]:.1f})",
                            f"radius={circle['radius']:.1f}",
                        )

                    if face_index is not None:
                        measurement = measurements.get(
                            (face_index, track_id)
                        )

                        print(f"  Face index: {face_index}")

                        if measurement is not None:
                            print(
                                "  Circle ratios:",
                                f"distance={measurement['distance_ratio']:.3f}",
                                f"face_scale={measurement['face_height_ratio']:.3f}",
                            )

                    print(
                        "  Identity:",
                        identity_label(decision),
                    )

                    print(
                        "  Observations:",
                        (
                            f"{decision.matching_observations}/"
                            f"{IDENTITY_REQUIRED} "
                            f"(window {decision.window_size}/{IDENTITY_WINDOW})"
                            if decision is not None
                            else "N/A"
                        ),
                    )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            if key in (ord("r"), ord("R")):
                tracker = config.build_person_tracker()
                stabilizer.reset()
                decisions.clear()
                previous_statuses.clear()
                print("\n[RESET] Tracking and identity history reset.")

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nIdentity camera test stopped.")
    print("No attendance records were created.")
    print("No camera frames were saved.")


if __name__ == "__main__":
    main()
