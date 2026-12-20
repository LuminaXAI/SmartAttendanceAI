from pathlib import Path
import time

import cv2
import numpy as np

from src.recognition_test import YUNET_PATH
from src.gate.gate_config import GateConfig
from src.gate.person_detector import PersonDetector


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "gates" / "main_entrance.json"
MODEL_PATH = ROOT / "models" / "person_detection_mediapipe_2023mar.onnx"


def make_full_body_box(row, width, height):
    """
    Estimate a full-body ROI from MediaPipe detector landmarks.

    Landmark order:
      0: hip center
      1: full-body point
      2: shoulder center
      3: upper-body point

    The square ROI is centered on the hip point, with radius
    equal to the distance between landmarks 0 and 1.
    """
    points = np.asarray(row[4:12], dtype=np.float32).reshape(4, 2)

    if not np.isfinite(points).all():
        return None, points, 0.0

    hip = points[0]
    full_body = points[1]

    radius = float(np.linalg.norm(hip - full_body))

    if not np.isfinite(radius) or radius < 2:
        return None, points, radius

    x1 = max(0, min(width - 1, int(round(hip[0] - radius))))
    y1 = max(0, min(height - 1, int(round(hip[1] - radius))))
    x2 = max(0, min(width - 1, int(round(hip[0] + radius))))
    y2 = max(0, min(height - 1, int(round(hip[1] + radius))))

    if x2 <= x1 or y2 <= y1:
        return None, points, radius

    return (x1, y1, x2, y2), points, radius


def face_metrics(face, body_box):
    fx, fy, fw, fh = map(float, face[:4])
    bx1, by1, bx2, by2 = map(float, body_box)

    face_x2 = fx + fw
    face_y2 = fy + fh

    ix1 = max(fx, bx1)
    iy1 = max(fy, by1)
    ix2 = min(face_x2, bx2)
    iy2 = min(face_y2, by2)

    intersection = (
        max(0.0, ix2 - ix1) *
        max(0.0, iy2 - iy1)
    )

    coverage = intersection / max(fw * fh, 1.0)

    center_x = (fx + face_x2) / 2
    center_y = (fy + face_y2) / 2

    horizontal = (center_x - bx1) / max(bx2 - bx1, 1.0)
    vertical = (center_y - by1) / max(by2 - by1, 1.0)

    return coverage, horizontal, vertical


def draw_text(frame, text, position, color, scale=0.48):
    cv2.putText(
        frame,
        str(text)[:110],
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def main():
    print("\n========== MEDIAPIPE PERSON LANDMARK DIAGNOSTIC ==========")

    config = GateConfig.load(CONFIG_PATH)

    detector = PersonDetector(
        model_path=MODEL_PATH,
        score_threshold=config.person_score_threshold,
        nms_threshold=0.30,
    )

    face_detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.85,
        0.30,
        5000,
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
        raise RuntimeError("Could not open configured camera.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    print("Camera:", config.camera_source)
    print("Stand facing the camera with your head and upper body visible.")
    print("Blue = original detector box.")
    print("Green = landmark-derived full-body ROI.")
    print("Red = YuNet face.")
    print("Press Q to exit.")
    print("No attendance, database writes, or image saving.")

    last_report = 0.0

    try:
        while True:
            ok, frame = camera.read()

            if not ok or frame is None:
                raise RuntimeError("Camera frame unavailable.")

            now = time.monotonic()
            height, width = frame.shape[:2]

            rows = detector.infer(frame)

            face_detector.setInputSize((width, height))
            _, faces = face_detector.detect(frame)

            if faces is None:
                faces = np.empty((0, 15), dtype=np.float32)

            display = frame.copy()
            candidates = []

            for index, row in enumerate(rows):
                if float(row[12]) < config.person_score_threshold:
                    continue

                roi, points, radius = make_full_body_box(
                    row,
                    width,
                    height,
                )

                if roi is None:
                    continue

                raw_box = tuple(
                    int(round(v)) for v in row[:4]
                )

                candidates.append({
                    "index": index,
                    "row": row,
                    "points": points,
                    "radius": radius,
                    "roi": roi,
                    "raw_box": raw_box,
                })

                rx1, ry1, rx2, ry2 = raw_box
                cv2.rectangle(
                    display,
                    (rx1, ry1),
                    (rx2, ry2),
                    (255, 150, 0),
                    2,
                )

                bx1, by1, bx2, by2 = roi
                cv2.rectangle(
                    display,
                    (bx1, by1),
                    (bx2, by2),
                    (0, 255, 0),
                    2,
                )

                draw_text(
                    display,
                    f"FULL ROI {index} score={float(row[12]):.2f}",
                    (bx1, max(18, by1 - 7)),
                    (0, 255, 0),
                )

                for point_index, point in enumerate(points):
                    px, py = map(int, np.round(point))

                    cv2.circle(
                        display,
                        (px, py),
                        5,
                        (0, 255, 255),
                        -1,
                    )

                    draw_text(
                        display,
                        f"P{point_index}",
                        (px + 5, py - 5),
                        (0, 255, 255),
                        0.38,
                    )

            for face_index, face in enumerate(faces):
                fx, fy, fw, fh = map(int, np.round(face[:4]))

                cv2.rectangle(
                    display,
                    (fx, fy),
                    (fx + fw, fy + fh),
                    (0, 0, 255),
                    2,
                )

                draw_text(
                    display,
                    f"FACE {face_index} {float(face[14]):.2f}",
                    (fx, max(18, fy - 7)),
                    (0, 0, 255),
                )

            draw_text(
                display,
                f"DETECTIONS:{len(candidates)} FACES:{len(faces)}",
                (10, 25),
                (255, 255, 255),
            )

            cv2.imshow(
                "Person Landmark / Full Body ROI Diagnostic",
                display,
            )

            if now - last_report >= 1.0:
                last_report = now

                print("\n" + "=" * 60)
                print(
                    f"DETECTIONS={len(candidates)} "
                    f"FACES={len(faces)}"
                )

                for item in candidates:
                    row = item["row"]
                    points = item["points"]

                    print(f"\nDETECTION {item['index']}")
                    print(
                        "  Original detector box:",
                        item["raw_box"],
                    )
                    print(
                        "  Landmark 0 - hip center:",
                        tuple(np.round(points[0], 1)),
                    )
                    print(
                        "  Landmark 1 - full body:",
                        tuple(np.round(points[1], 1)),
                    )
                    print(
                        "  Landmark 2 - shoulder center:",
                        tuple(np.round(points[2], 1)),
                    )
                    print(
                        "  Landmark 3 - upper body:",
                        tuple(np.round(points[3], 1)),
                    )
                    print(
                        f"  Full-body radius: {item['radius']:.1f}px"
                    )
                    print(
                        "  Estimated full-body ROI:",
                        item["roi"],
                    )

                    for face_index, face in enumerate(faces):
                        coverage, horizontal, vertical = face_metrics(
                            face,
                            item["roi"],
                        )

                        print(
                            f"  FACE {face_index}: "
                            f"coverage={coverage:.3f}, "
                            f"horizontal={horizontal:.3f}, "
                            f"vertical={vertical:.3f}"
                        )

                if len(faces) and not candidates:
                    print("No valid full-body landmark ROI.")

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nDiagnostic stopped. No attendance records created.")


if __name__ == "__main__":
    main()
