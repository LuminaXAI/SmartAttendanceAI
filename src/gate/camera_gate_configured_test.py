from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np

from src.gate.gate_config import GateConfig
from src.gate.person_detector import PersonDetector
from src.gate.person_tracker import PersonTracker


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "person_detection_mediapipe_2023mar.onnx"
CONFIG_PATH = ROOT / "config" / "gates" / "main_entrance.json"


def draw_text(frame, text, position, color=(255, 255, 255), scale=0.55):
    cv2.putText(
        frame,
        text[:110],
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def prepare_detections(results, width, height, threshold):
    valid = []

    for detection in results:
        row = np.asarray(detection, dtype=np.float32).copy()

        x1, y1, x2, y2 = map(float, row[:4])

        if not np.isfinite(row).all():
            continue

        if float(row[12]) < threshold:
            continue

        x1 = max(0.0, min(width - 1.0, x1))
        y1 = max(0.0, min(height - 1.0, y1))
        x2 = max(0.0, min(width - 1.0, x2))
        y2 = max(0.0, min(height - 1.0, y2))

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

    cv2.line(frame, start, end, (0, 255, 255), 3)

    dx = gate.end[0] - gate.start[0]
    dy = gate.end[1] - gate.start[1]
    length = np.hypot(dx, dy)

    nx = -dy / length
    ny = dx / length

    midpoint = (
        (gate.start[0] + gate.end[0]) / 2,
        (gate.start[1] + gate.end[1]) / 2,
    )

    offset = max(45, min(frame.shape[:2]) * 0.14)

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
        0.50,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        "SIDE B (+)",
        side_b,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        2,
    )

    # Entry arrow points from the configured origin side to destination side.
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
        3,
        tipLength=0.25,
    )


def main():
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    config = GateConfig.load(CONFIG_PATH)

    print("\n========== CONFIGURED SMART GATE ==========")
    print("Configuration:", CONFIG_PATH)
    print("Camera source:", config.camera_source)
    print("Entry direction:", config.entry_direction)
    print("Gate start:", config.gate_start)
    print("Gate end:", config.gate_end)

    print("\nInitializing person detector...")

    detector = PersonDetector(
        model_path=MODEL_PATH,
        score_threshold=config.person_score_threshold,
        nms_threshold=0.30,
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

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    tracker = None
    crossing_detector = None
    gate = None

    entry_count = 0
    exit_count = 0

    last_time = None
    fps = 0.0

    recent_events = deque(maxlen=5)

    print("\nCamera started.")
    print("R = Reset counters and tracking")
    print("Q = Exit")
    print("Attendance writing: DISABLED")

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Camera frame unavailable.")

            now = time.monotonic()

            height, width = frame.shape[:2]

            if tracker is None:
                gate = config.to_gate_line(width, height)
                crossing_detector = config.build_crossing_detector(
                    width,
                    height,
                )

                tracker = PersonTracker(
                    max_center_distance_px=(
                        config.max_center_distance_ratio
                        * min(width, height)
                    ),
                    max_missed_frames=config.max_missed_frames,
                    min_iou=config.min_iou,
                )

                print(
                    f"\nActual camera resolution: {width}x{height}"
                )

            if last_time is not None:
                elapsed = now - last_time

                if elapsed > 0:
                    instant_fps = 1.0 / elapsed
                    fps = (
                        instant_fps
                        if fps == 0
                        else 0.85 * fps + 0.15 * instant_fps
                    )

            last_time = now

            # Detect people.
            raw = detector.infer(frame)

            detections = prepare_detections(
                raw,
                width,
                height,
                config.person_score_threshold,
            )

            # Track each detected person.
            persons = tracker.update(
                detections,
                timestamp=now,
            )

            # Remove states for expired tracks.
            for removed_id in tracker.last_removed_ids:
                crossing_detector.forget(removed_id)

            # Evaluate confirmed gate crossings.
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

                if action == "ENTRY":
                    entry_count += 1
                else:
                    exit_count += 1

                message = (
                    f"{action} | Track {event.track_id} "
                    f"| {event.direction}"
                )

                recent_events.appendleft((message, now))

                print("[CROSSING]", message)

            # Draw the configured gate and its sides.
            draw_gate(
                frame,
                gate,
                config.entry_direction,
            )

            # Draw people and temporary tracking identifiers.
            for person in persons:
                x1, y1, x2, y2 = map(int, person.bbox)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 200, 0),
                    2,
                )

                center = tuple(map(int, person.centroid))

                cv2.circle(
                    frame,
                    center,
                    5,
                    (0, 0, 255),
                    -1,
                )

                draw_text(
                    frame,
                    f"ID {person.track_id} | {person.confidence:.2f}",
                    (x1, max(20, y1 - 8)),
                    (0, 255, 0),
                    0.48,
                )

            # Show live metrics.
            draw_text(frame, f"VISIBLE PERSONS: {len(persons)}", (15, 25))
            draw_text(frame, f"ACTIVE TRACKS: {tracker.active_track_count}", (15, 52))
            draw_text(frame, f"FPS: {fps:.1f}", (15, 79))

            draw_text(
                frame,
                f"ENTRY COUNT: {entry_count}",
                (15, 110),
                (0, 255, 0),
            )

            draw_text(
                frame,
                f"EXIT COUNT: {exit_count}",
                (15, 137),
                (0, 165, 255),
            )

            draw_text(
                frame,
                f"CONFIGURED ENTRY: {config.entry_direction}",
                (15, 164),
                (255, 255, 0),
            )

            event_y = 195

            for message, event_time in recent_events:
                if now - event_time <= 7:
                    draw_text(
                        frame,
                        message,
                        (15, event_y),
                        (0, 255, 0),
                        0.47,
                    )
                    event_y += 23

            draw_text(
                frame,
                "Q: EXIT | R: RESET | NO ATTENDANCE RECORDS",
                (15, height - 15),
                (255, 255, 255),
                0.43,
            )

            cv2.imshow(
                "SmartAttendanceAI - Configured Gate Test",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("r"), ord("R")):
                tracker.reset()

                crossing_detector = config.build_crossing_detector(
                    width,
                    height,
                )

                entry_count = 0
                exit_count = 0
                recent_events.clear()

                print("\nTracking and test counters reset.")

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nConfigured gate test stopped.")
    print("Final test counters:")
    print("Entry:", entry_count)
    print("Exit:", exit_count)
    print("No attendance events were saved.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest interrupted.")
    except Exception as exc:
        print(f"\nConfigured gate test failed: {exc}")