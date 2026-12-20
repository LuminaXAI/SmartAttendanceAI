from pathlib import Path
import math
import time

import cv2
import numpy as np

from src.gate.gate_config import GateConfig
from src.gate.person_detector import PersonDetector


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "gates" / "main_entrance.json"
PERSON_MODEL = ROOT / "models" / "person_detection_mediapipe_2023mar.onnx"

MIN_FACE_CONFIDENCE = 0.85
MAX_CENTER_DISTANCE_RATIO = 0.45
MIN_FACE_HEIGHT_RATIO = 0.18
MAX_FACE_HEIGHT_RATIO = 0.85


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


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def map_tracks_to_detections(persons, detections):
    """
    Match tracker output back to current-frame detector rows.
    The tracker preserves the detector bbox for observed tracks.
    """
    remaining = list(range(len(detections)))
    mapped = {}

    for person in persons:
        best_index = None
        best_iou = 0.0

        for index in remaining:
            score = box_iou(person.bbox, detections[index][:4])

            if score > best_iou:
                best_iou = score
                best_index = index

        if best_index is not None and best_iou >= 0.95:
            mapped[person.track_id] = detections[best_index]
            remaining.remove(best_index)

    return mapped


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

    min_radius = 20.0
    max_radius = 0.90 * math.hypot(frame_width, frame_height)

    if radius < min_radius or radius > max_radius:
        return None

    return {
        "center": shoulder,
        "radius": radius,
        "shoulder": shoulder,
        "upper_body": upper_body,
    }


def evaluate_pair(face, circle):
    fx, fy, fw, fh = map(float, face[:4])
    confidence = float(face[14])

    center = np.array(
        [fx + fw / 2.0, fy + fh / 2.0],
        dtype=np.float64,
    )

    distance = float(
        np.linalg.norm(center - circle["center"])
    )

    radius = circle["radius"]

    distance_ratio = distance / radius
    face_height_ratio = fh / radius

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
        "distance": distance,
        "radius": radius,
        "distance_ratio": distance_ratio,
        "face_height_ratio": face_height_ratio,
        "checks": checks,
        "candidate": all(checks.values()),
    }


def draw_text(frame, message, position, color, scale=0.48):
    cv2.putText(
        frame,
        str(message)[:100],
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def main():
    print("\n========== FACE / UPPER-BODY CIRCLE TEST ==========")

    config = GateConfig.load(CONFIG_PATH)

    detector = PersonDetector(
        model_path=PERSON_MODEL,
        score_threshold=config.person_score_threshold,
        nms_threshold=0.30,
    )

    tracker = config.build_person_tracker()

    face_detector = cv2.FaceDetectorYN.create(
        str(ROOT / "models" / "face_detection_yunet_2026may.onnx"),
        "",
        (320, 320),
        0.85,
        0.30,
        5000,
    )

    backend = (
        cv2.CAP_DSHOW
        if isinstance(config.camera_source, int)
        else cv2.CAP_ANY
    )

    camera = cv2.VideoCapture(config.camera_source, backend)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open configured camera.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    print("Camera:", config.camera_source)
    print("Association: experimental upper-body circle.")
    print("Maximum center distance ratio:", MAX_CENTER_DISTANCE_RATIO)
    print("Face height ratio:", MIN_FACE_HEIGHT_RATIO, "to", MAX_FACE_HEIGHT_RATIO)
    print("One-to-one matching is mandatory.")
    print("No SFace, database access or attendance writes.")
    print("Press Q to exit.")

    last_report = 0.0

    try:
        while True:
            ok, frame = camera.read()

            if not ok or frame is None:
                raise RuntimeError("Camera frame unavailable.")

            now = time.monotonic()
            height, width = frame.shape[:2]

            raw_people = detector.infer(frame)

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

            rows_by_track = map_tracks_to_detections(
                persons,
                detections,
            )

            face_detector.setInputSize((width, height))
            _, faces = face_detector.detect(frame)

            if faces is None:
                faces = np.empty((0, 15), dtype=np.float32)

            circles = {}

            for person in persons:
                row = rows_by_track.get(person.track_id)

                if row is None:
                    continue

                circle = upper_circle_from_row(
                    row,
                    width,
                    height,
                )

                if circle is not None:
                    circles[person.track_id] = circle

            # Build a candidate graph.
            face_candidates = {
                i: [] for i in range(len(faces))
            }

            track_candidates = {
                person.track_id: [] for person in persons
            }

            pair_results = {}

            for face_index, face in enumerate(faces):
                for track_id, circle in circles.items():
                    result = evaluate_pair(face, circle)

                    pair_results[(face_index, track_id)] = result

                    if result["candidate"]:
                        face_candidates[face_index].append(track_id)
                        track_candidates[track_id].append(face_index)

            # Accept only isolated one-to-one pairs.
            accepted = {}

            for face_index, candidate_tracks in face_candidates.items():
                if len(candidate_tracks) != 1:
                    continue

                track_id = candidate_tracks[0]

                if len(track_candidates[track_id]) != 1:
                    continue

                accepted[face_index] = track_id

            ambiguous_faces = {
                face_index
                for face_index, candidate_tracks in face_candidates.items()
                if len(candidate_tracks) > 1
                or (
                    len(candidate_tracks) == 1
                    and len(track_candidates[candidate_tracks[0]]) > 1
                )
            }

            display = frame.copy()

            # Draw tracks and their upper-body circles.
            for person in persons:
                x1, y1, x2, y2 = map(
                    int,
                    map(round, person.bbox),
                )

                color = (255, 180, 0)

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

                draw_text(
                    display,
                    f"TRACK {person.track_id}",
                    (x1, max(20, y1 - 7)),
                    color,
                )

                circle = circles.get(person.track_id)

                if circle is not None:
                    cx, cy = map(
                        int,
                        np.round(circle["center"]),
                    )

                    radius = int(round(circle["radius"]))

                    cv2.circle(
                        display,
                        (cx, cy),
                        radius,
                        (0, 255, 255),
                        2,
                    )

            # Draw face result.
            for face_index, face in enumerate(faces):
                x, y, fw, fh = map(int, np.round(face[:4]))

                if face_index in accepted:
                    track_id = accepted[face_index]
                    color = (0, 255, 0)
                    label = f"FACE {face_index} -> TRACK {track_id}"
                elif face_index in ambiguous_faces:
                    color = (0, 165, 255)
                    label = f"FACE {face_index} AMBIGUOUS"
                else:
                    color = (0, 0, 255)
                    label = f"FACE {face_index} UNMATCHED"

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
                    (x, max(20, y - 7)),
                    color,
                )

            draw_text(
                display,
                f"TRACKS:{len(persons)} FACES:{len(faces)} "
                f"ACCEPTED:{len(accepted)}",
                (10, 25),
                (255, 255, 255),
            )

            draw_text(
                display,
                "EXPERIMENTAL ONLY - NO ATTENDANCE",
                (10, height - 15),
                (0, 255, 255),
                0.43,
            )

            cv2.imshow(
                "Face / Upper Body Circle Association",
                display,
            )

            # Console measurements once per second.
            if now - last_report >= 1.0:
                last_report = now

                print("\n" + "=" * 65)
                print(
                    f"TRACKS={len(persons)} "
                    f"FACES={len(faces)} "
                    f"ACCEPTED={len(accepted)}"
                )

                for person in persons:
                    circle = circles.get(person.track_id)

                    if circle is None:
                        print(
                            f"TRACK {person.track_id}: "
                            "NO VALID UPPER-BODY CIRCLE"
                        )
                        continue

                    print(
                        f"\nTRACK {person.track_id}: "
                        f"upper_center="
                        f"({circle['center'][0]:.1f},"
                        f"{circle['center'][1]:.1f}) "
                        f"radius={circle['radius']:.1f}"
                    )

                    for face_index, face in enumerate(faces):
                        result = pair_results.get(
                            (face_index, person.track_id)
                        )

                        if result is None:
                            continue

                        checks = {
                            key: ("PASS" if value else "FAIL")
                            for key, value in result["checks"].items()
                        }

                        print(
                            f"  FACE {face_index}: "
                            f"confidence={result['confidence']:.3f} "
                            f"distance={result['distance']:.1f}px "
                            f"distance/radius={result['distance_ratio']:.3f} "
                            f"face_height/radius={result['face_height_ratio']:.3f}"
                        )

                        print("    checks:", checks)

                        print(
                            "    RESULT:",
                            "CANDIDATE"
                            if result["candidate"]
                            else "REJECTED",
                        )

                print("\nONE-TO-ONE RESULTS:")

                for face_index, track_id in accepted.items():
                    print(
                        f"  FACE {face_index} -> TRACK {track_id}"
                    )

                for face_index in ambiguous_faces:
                    print(f"  FACE {face_index}: AMBIGUOUS")

                for face_index in range(len(faces)):
                    if (
                        face_index not in accepted
                        and face_index not in ambiguous_faces
                    ):
                        print(f"  FACE {face_index}: UNMATCHED")

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nTest stopped.")
    print("No attendance records were created.")
    print("No camera frames were saved.")


if __name__ == "__main__":
    main()
