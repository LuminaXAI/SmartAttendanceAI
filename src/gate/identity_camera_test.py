from collections import deque
from pathlib import Path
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
from src.gate.person_tracker import PersonTracker
from src.gate.crossing_detector import GateCrossingDetector
from src.gate.face_track_association import FaceTrackAssociation
from src.gate.identity_stabilizer import TrackIdentityStabilizer


ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "config" / "gates" / "main_entrance.json"

IDENTITY_WINDOW = 7
IDENTITY_REQUIRED = 5


def draw_text(frame, text, position, color=(255, 255, 255), scale=0.52):
    cv2.putText(
        frame,
        str(text)[:105],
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


def draw_gate(frame, gate, entry_direction):
    start = tuple(map(int, gate.start))
    end = tuple(map(int, gate.end))

    cv2.line(
        frame,
        start,
        end,
        (0, 255, 255),
        3,
    )

    dx = gate.end[0] - gate.start[0]
    dy = gate.end[1] - gate.start[1]
    length = np.hypot(dx, dy)

    nx = -dy / length
    ny = dx / length

    midpoint = (
        (gate.start[0] + gate.end[0]) / 2,
        (gate.start[1] + gate.end[1]) / 2,
    )

    offset = max(35, min(frame.shape[:2]) * 0.12)

    side_a = (
        int(midpoint[0] - nx * offset),
        int(midpoint[1] - ny * offset),
    )

    side_b = (
        int(midpoint[0] + nx * offset),
        int(midpoint[1] + ny * offset),
    )

    cv2.putText(
        frame,
        "SIDE A (-)",
        side_a,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        "SIDE B (+)",
        side_b,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        2,
    )

    sign = 1 if entry_direction == "A_TO_B" else -1

    arrow_start = (
        int(midpoint[0] - sign * nx * offset * 0.65),
        int(midpoint[1] - sign * ny * offset * 0.65),
    )

    arrow_end = (
        int(midpoint[0] + sign * nx * offset * 0.65),
        int(midpoint[1] + sign * ny * offset * 0.65),
    )

    cv2.arrowedLine(
        frame,
        arrow_start,
        arrow_end,
        (255, 255, 0),
        2,
        tipLength=0.25,
    )


def main():
    for path in (
        CONFIG_PATH,
        YUNET_PATH,
        SFACE_PATH,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    config = GateConfig.load(CONFIG_PATH)

    print("\n========== FACE / TRACK IDENTITY TEST ==========")
    print("Gate configuration:", CONFIG_PATH)
    print("Camera:", config.camera_source)

    print("\n[1/6] Initializing person detector...")

    person_detector = PersonDetector(
        model_path=(
            ROOT / "models"
            / "person_detection_mediapipe_2023mar.onnx"
        ),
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

    print("[6/6] Initializing association and identity stabilization...")

    association = FaceTrackAssociation(
        min_face_confidence=0.85,
    )

    identity_stabilizer = TrackIdentityStabilizer(
        window_size=IDENTITY_WINDOW,
        min_consistent=IDENTITY_REQUIRED,
        min_winner_margin=2,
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

    previous_time = None
    fps = 0.0

    gate = None
    crossing_detector = None

    entry_count = 0
    exit_count = 0

    decisions = {}
    previous_statuses = {}

    recent_events = deque(maxlen=4)

    print("\nCamera started.")
    print("Identity stabilization: 5 matches in a 7-frame window.")
    print("A Track ID is not an employee ID.")
    print("Attendance recording: DISABLED.")
    print("\nR = Reset tracking and identity history")
    print("Q = Exit")

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Camera frame unavailable.")

            now = time.monotonic()

            height, width = frame.shape[:2]

            if gate is None:
                gate = config.to_gate_line(width, height)
                crossing_detector = config.build_crossing_detector(
                    width,
                    height,
                )

                print(
                    f"\nCamera resolution: {width}x{height}"
                )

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

            # 1. Detect full-body people.
            raw_people = person_detector.infer(frame)

            person_detections = prepare_person_detections(
                raw_people,
                width,
                height,
                config.person_score_threshold,
            )

            # 2. Update temporary person tracking IDs.
            persons = tracker.update(
                person_detections,
                timestamp=now,
            )

            # Forget identity history when a track expires.
            for removed_id in tracker.last_removed_ids:
                identity_stabilizer.forget(removed_id)
                crossing_detector.forget(removed_id)
                decisions.pop(removed_id, None)
                previous_statuses.pop(removed_id, None)

            # 3. Detect faces with YuNet.
            face_detector.setInputSize((width, height))

            _, faces = face_detector.detect(frame)

            if faces is None:
                faces = np.empty((0, 15), dtype=np.float32)

            # 4. Associate detected faces with current person tracks.
            batch = association.associate(
                persons,
                faces,
            )

            matches_by_track = {
                item.track_id: item
                for item in batch.matches
            }

            ambiguous_tracks = set(
                batch.ambiguous_track_ids
            )

            # 5. Resolve and stabilize one identity per Track ID.
            current_decisions = {}

            for person in persons:
                track_id = person.track_id

                if track_id in ambiguous_tracks:
                    decision = identity_stabilizer.observe(
                        track_id,
                        result="AMBIGUOUS",
                    )

                elif track_id not in matches_by_track:
                    decision = identity_stabilizer.observe(
                        track_id,
                        result="NO_ASSOCIATION",
                    )

                else:
                    association_match = matches_by_track[track_id]
                    face = faces[association_match.face_index]

                    try:
                        aligned = recognizer.alignCrop(
                            frame,
                            face.astype(np.float32),
                        )

                        feature = recognizer.feature(aligned)

                        employee, score, result = identify_employee(
                            feature,
                            templates,
                        )

                        if result == "MATCH":
                            observation_employee = {
                                "employee_code": employee["employee_code"],
                                "full_name": employee["full_name"],
                            }
                        else:
                            observation_employee = None

                        decision = identity_stabilizer.observe(
                            track_id,
                            result=result,
                            employee=observation_employee,
                            similarity=score,
                        )

                    except Exception as exc:
                        print(
                            f"[FACE ERROR] Track {track_id}: {exc}"
                        )

                        decision = identity_stabilizer.observe(
                            track_id,
                            result="INVALID",
                        )

                current_decisions[track_id] = decision
                decisions[track_id] = decision

                if previous_statuses.get(track_id) != decision.status:
                    print(
                        f"[IDENTITY] Track {track_id}: "
                        f"{decision.status}"
                    )

                    previous_statuses[track_id] = decision.status

            # 6. Process gate crossings.
            for person in persons:
                event = crossing_detector.update(
                    person.track_id,
                    person.centroid,
                    timestamp=now,
                )

                if event is None:
                    continue

                action = config.attendance_direction(
                    event.direction
                )

                decision = current_decisions.get(
                    person.track_id
                )

                if (
                    decision is not None
                    and decision.status == "IDENTITY_STABLE"
                ):
                    identity_label = decision.employee_code
                else:
                    identity_label = "IDENTITY NOT STABLE"

                message = (
                    f"{action} | Track {person.track_id} "
                    f"| {identity_label}"
                )

                recent_events.appendleft((message, now))

                if action == "ENTRY":
                    entry_count += 1
                else:
                    exit_count += 1

                print("[GATE TEST]", message)

            # 7. Draw configured virtual gate.
            draw_gate(
                frame,
                gate,
                config.entry_direction,
            )

            # 8. Draw person boxes and identity statuses.
            for person in persons:
                x1, y1, x2, y2 = map(int, person.bbox)
                track_id = person.track_id

                decision = current_decisions.get(track_id)

                if decision is None:
                    status = "NO IDENTITY"
                    color = (0, 165, 255)

                elif decision.status == "IDENTITY_STABLE":
                    status = (
                        f"{decision.employee_code} "
                        f"| {decision.similarity:.3f}"
                    )
                    color = (0, 200, 0)

                elif decision.status == "AMBIGUOUS":
                    status = "AMBIGUOUS"
                    color = (0, 165, 255)

                elif decision.status == "UNKNOWN":
                    status = "UNKNOWN"
                    color = (0, 0, 255)

                elif decision.status == "INVALID":
                    status = "INVALID"
                    color = (0, 0, 255)

                else:
                    count = decision.matching_observations

                    status = (
                        f"IDENTITY PENDING "
                        f"{count}/{IDENTITY_REQUIRED}"
                    )
                    color = (0, 200, 255)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

                draw_text(
                    frame,
                    f"TRACK {track_id} | {status}",
                    (x1, max(18, y1 - 8)),
                    color,
                    0.46,
                )

            # 9. Draw face associations.
            matched_faces = {
                item.face_index: item
                for item in batch.matches
            }

            ambiguous_face_indices = set(
                batch.ambiguous_face_indices
            )

            for index, face in enumerate(faces):
                x, y, box_width, box_height = map(
                    int,
                    face[:4],
                )

                if index in matched_faces:
                    item = matched_faces[index]
                    color = (0, 255, 0)
                    label = f"FACE -> TRACK {item.track_id}"

                elif index in ambiguous_face_indices:
                    color = (0, 165, 255)
                    label = "AMBIGUOUS FACE"

                else:
                    color = (0, 0, 255)
                    label = "UNASSOCIATED FACE"

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + box_width, y + box_height),
                    color,
                    2,
                )

                draw_text(
                    frame,
                    label,
                    (x, max(18, y - 5)),
                    color,
                    0.42,
                )

            # 10. Metrics.
            stable_count = sum(
                decision.status == "IDENTITY_STABLE"
                for decision in current_decisions.values()
            )

            draw_text(
                frame,
                f"VISIBLE PERSONS: {len(persons)}",
                (15, 25),
            )

            draw_text(
                frame,
                f"DETECTED FACES: {len(faces)}",
                (15, 50),
            )

            draw_text(
                frame,
                f"ACTIVE TRACKS: {tracker.active_track_count}",
                (15, 75),
            )

            draw_text(
                frame,
                f"STABLE IDENTITIES: {stable_count}",
                (15, 100),
                (0, 255, 0),
            )

            draw_text(
                frame,
                f"FPS: {fps:.1f}",
                (15, 125),
            )

            draw_text(
                frame,
                f"TEST ENTRY: {entry_count}",
                (15, 155),
                (0, 255, 0),
            )

            draw_text(
                frame,
                f"TEST EXIT: {exit_count}",
                (15, 180),
                (0, 165, 255),
            )

            event_y = 215

            for message, event_time in recent_events:
                if now - event_time <= 6:
                    draw_text(
                        frame,
                        message,
                        (15, event_y),
                        (255, 255, 0),
                        0.43,
                    )
                    event_y += 22

            draw_text(
                frame,
                "IDENTITY TEST ONLY | NO ATTENDANCE RECORDS",
                (15, height - 15),
                (255, 255, 255),
                0.43,
            )

            cv2.imshow(
                "SmartAttendanceAI - Face Track Identity Test",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("r"), ord("R")):
                tracker.reset()
                identity_stabilizer.reset()
                crossing_detector = config.build_crossing_detector(
                    width,
                    height,
                )

                decisions.clear()
                previous_statuses.clear()
                recent_events.clear()

                entry_count = 0
                exit_count = 0

                print("\nTracking and identity histories reset.")

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nIdentity camera test stopped.")
    print("No attendance records were created.")
    print("No camera frames were saved.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest interrupted.")
    except Exception as exc:
        print(f"\nIdentity camera test failed: {exc}")