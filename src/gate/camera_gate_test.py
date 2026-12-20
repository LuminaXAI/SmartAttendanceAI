from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np

from src.gate.person_detector import PersonDetector
from src.gate.person_tracker import PersonTracker
from src.gate.crossing_detector import (
    GateLine,
    GateCrossingDetector,
)


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "person_detection_mediapipe_2023mar.onnx"

CAMERA_INDEX = 0

# Initial virtual line position.
# We will calibrate these coordinates to the real entrance later.
GATE_X_RATIO = 0.50
GATE_TOP_RATIO = 0.10
GATE_BOTTOM_RATIO = 0.90

PERSON_SCORE_THRESHOLD = 0.50


def prepare_detections(results, frame_width, frame_height):
    """
    Clip model boxes to the frame and reject invalid boxes.
    Preserve the original 13-column detector output.
    """

    valid = []

    for detection in results:
        row = np.asarray(detection, dtype=np.float32).copy()

        x1, y1, x2, y2 = map(float, row[:4])
        score = float(row[12])

        if score < PERSON_SCORE_THRESHOLD:
            continue

        x1 = max(0.0, min(float(frame_width - 1), x1))
        y1 = max(0.0, min(float(frame_height - 1), y1))
        x2 = max(0.0, min(float(frame_width - 1), x2))
        y2 = max(0.0, min(float(frame_height - 1), y2))

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width < 12 or box_height < 30:
            continue

        row[:4] = [x1, y1, x2, y2]
        valid.append(row)

    if not valid:
        return np.empty((0, 13), dtype=np.float32)

    return np.stack(valid).astype(np.float32)


def draw_text(frame, text, position, color=(255, 255, 255), scale=0.55):
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Person detector model missing: {MODEL_PATH}")

    print("\n========== SMART GATE CAMERA TEST ==========")

    print("[1/4] Initializing person detector...")

    detector = PersonDetector(
        model_path=MODEL_PATH,
        score_threshold=PERSON_SCORE_THRESHOLD,
        nms_threshold=0.30,
    )

    print("[2/4] Initializing PersonTracker...")

    tracker = PersonTracker(
        max_center_distance_px=150,
        max_missed_frames=12,
        min_iou=0.01,
    )

    print("[3/4] Initializing virtual gate...")

    crossing_detector = None
    gate = None

    print("[4/4] Opening camera...")

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW,
    )

    if not camera.isOpened():
        raise RuntimeError("Could not open camera 0.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    previous_time = None
    fps_smoothed = 0.0

    recent_events = deque(maxlen=4)

    print("\nCamera started.")
    print("Move through the displayed virtual line.")
    print("The system will only display crossing events.")
    print("No attendance records or images will be saved.")
    print("\nQ = Exit")
    print("R = Reset tracking")

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Could not read camera frame.")

            now = time.monotonic()

            height, width = frame.shape[:2]

            if gate is None:
                gate = GateLine(
                    start=(
                        width * GATE_X_RATIO,
                        height * GATE_TOP_RATIO,
                    ),
                    end=(
                        width * GATE_X_RATIO,
                        height * GATE_BOTTOM_RATIO,
                    ),
                    hysteresis_px=10,
                    segment_margin=0.05,
                )

                crossing_detector = GateCrossingDetector(
                    gate=gate,
                    confirm_frames=3,
                    max_gap_seconds=3.0,
                    max_crossing_step_px=280,
                )

            if previous_time is not None:
                delta = now - previous_time

                if delta > 0:
                    instant_fps = 1.0 / delta

                    if fps_smoothed == 0:
                        fps_smoothed = instant_fps
                    else:
                        fps_smoothed = (
                            0.85 * fps_smoothed
                            + 0.15 * instant_fps
                        )

            previous_time = now

            # 1. Detect persons.
            raw_detections = detector.infer(frame)

            detections = prepare_detections(
                raw_detections,
                width,
                height,
            )

            # 2. Assign and update temporary tracking IDs.
            persons = tracker.update(
                detections,
                timestamp=now,
            )

            # 3. Remove stale crossing states.
            for removed_id in tracker.last_removed_ids:
                crossing_detector.forget(removed_id)

            # 4. Analyze crossing direction.
            for person in persons:
                crossing = crossing_detector.update(
                    track_id=person.track_id,
                    centroid=person.centroid,
                    timestamp=now,
                )

                if crossing is not None:
                    message = (
                        f"Track {crossing.track_id}: "
                        f"{crossing.direction}"
                    )

                    recent_events.appendleft(
                        (message, now)
                    )

                    print(
                        f"[GATE CROSSING] {message} | "
                        f"Point: {crossing.crossing_point} | "
                        f"Confidence: "
                        f"{next((p.confidence for p in persons if p.track_id == crossing.track_id), 0):.3f}"
                    )

            # 5. Draw virtual line.
            start = (
                int(gate.start[0]),
                int(gate.start[1]),
            )

            end = (
                int(gate.end[0]),
                int(gate.end[1]),
            )

            cv2.line(
                frame,
                start,
                end,
                (0, 255, 255),
                3,
            )

            draw_text(
                frame,
                "VIRTUAL GATE",
                (start[0] + 10, start[1] + 20),
                (0, 255, 255),
            )

            draw_text(
                frame,
                "SIDE A / SIDE B",
                (15, height - 46),
            )

            # 6. Draw tracked people.
            for person in persons:
                x1, y1, x2, y2 = map(int, person.bbox)

                color = (0, 200, 0)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

                center = (
                    int(person.centroid[0]),
                    int(person.centroid[1]),
                )

                cv2.circle(
                    frame,
                    center,
                    5,
                    (0, 0, 255),
                    -1,
                )

                label = (
                    f"ID {person.track_id} "
                    f"| {person.confidence:.2f}"
                )

                draw_text(
                    frame,
                    label,
                    (x1, max(20, y1 - 8)),
                    color,
                    0.50,
                )

            # 7. Display status.
            draw_text(
                frame,
                f"VISIBLE PERSONS: {len(persons)}",
                (15, 28),
            )

            draw_text(
                frame,
                f"ACTIVE TRACKS: {tracker.active_track_count}",
                (15, 55),
            )

            draw_text(
                frame,
                f"FPS: {fps_smoothed:.1f}",
                (15, 82),
            )

            draw_text(
                frame,
                "DIRECTION: A_TO_B / B_TO_A",
                (15, 109),
                (0, 255, 255),
            )

            # Show recent crossings for a short period.
            event_y = 145

            for message, event_time in recent_events:
                if now - event_time <= 5.0:
                    draw_text(
                        frame,
                        message,
                        (15, event_y),
                        (0, 255, 0),
                        0.50,
                    )
                    event_y += 24

            draw_text(
                frame,
                "Q: EXIT | R: RESET TRACKING | NO ATTENDANCE",
                (15, height - 18),
                (255, 255, 255),
                0.45,
            )

            cv2.imshow(
                "SmartAttendanceAI - Smart Gate Test",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("r"), ord("R")):
                tracker.reset()
                crossing_detector = GateCrossingDetector(
                    gate=gate,
                    confirm_frames=3,
                    max_gap_seconds=3.0,
                    max_crossing_step_px=280,
                )

                recent_events.clear()
                print("\nTracking session reset.")

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nSmart Gate camera test stopped.")
    print("No attendance events were created.")
    print("No camera frames were saved.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest interrupted.")
    except Exception as exc:
        print(f"\nSmart Gate test failed: {exc}")