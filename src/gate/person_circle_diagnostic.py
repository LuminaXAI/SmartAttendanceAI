from pathlib import Path
import time
import math

import cv2
import numpy as np

from src.recognition_test import YUNET_PATH
from src.gate.gate_config import GateConfig
from src.gate.person_detector import PersonDetector

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "gates" / "main_entrance.json"
MODEL_PATH = ROOT / "models" / "person_detection_mediapipe_2023mar.onnx"


def safe_point(point):
    values = np.asarray(point, dtype=np.float64)

    if values.shape != (2,) or not np.isfinite(values).all():
        return None

    if np.max(np.abs(values)) > 100000:
        return None

    return tuple(int(round(v)) for v in values)


def circle_info(center, endpoint):
    center = np.asarray(center, dtype=np.float64)
    endpoint = np.asarray(endpoint, dtype=np.float64)

    if not np.isfinite(center).all() or not np.isfinite(endpoint).all():
        return None

    radius = float(np.linalg.norm(center - endpoint))

    if not math.isfinite(radius) or radius < 1:
        return None

    return center, radius


def draw_model_detection(frame, row, index):
    x1, y1, x2, y2 = map(int, np.round(row[:4]))
    points = np.asarray(row[4:12], dtype=np.float64).reshape(4, 2)
    score = float(row[12])

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    draw_text(
        frame,
        f"DETECTION {index} SCORE={score:.2f}",
        (x1, max(18, y1 - 7)),
        (0, 255, 0),
    )

    hip = points[0]
    full_body = points[1]
    shoulder = points[2]
    upper_body = points[3]

    full_circle = circle_info(hip, full_body)
    upper_circle = circle_info(shoulder, upper_body)

    if full_circle is not None:
        center, radius = full_circle
        center_int = safe_point(center)

        if center_int is not None and radius <= 10000:
            cv2.circle(
                frame,
                center_int,
                max(1, int(round(radius))),
                (255, 0, 0),
                2,
            )

    if upper_circle is not None:
        center, radius = upper_circle
        center_int = safe_point(center)

        if center_int is not None and radius <= 10000:
            cv2.circle(
                frame,
                center_int,
                max(1, int(round(radius))),
                (0, 255, 255),
                2,
            )

    colors = [
        (0, 0, 255),
        (255, 0, 255),
        (255, 255, 0),
        (0, 165, 255),
    ]

    names = ["HIP", "FULL", "SHOULDER", "UPPER"]

    for point_index, point in enumerate(points):
        pos = safe_point(point)

        if pos is None:
            continue

        cv2.circle(
            frame,
            pos,
            5,
            colors[point_index],
            -1,
        )

        draw_text(
            frame,
            names[point_index],
            (pos[0] + 5, pos[1] - 5),
            colors[point_index],
            0.4,
        )

    return full_circle, upper_circle, points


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
    print("\n========== OFFICIAL MEDIAPIPE CIRCLE DIAGNOSTIC ==========")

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

    backend = (
        cv2.CAP_DSHOW
        if isinstance(config.camera_source, int)
        else cv2.CAP_ANY
    )

    camera = cv2.VideoCapture(config.camera_source, backend)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open camera.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    print("Camera:", config.camera_source)
    print("Blue circle: full body")
    print("Yellow circle: upper body")
    print("Green rectangle: original detector output box")
    print("Red rectangle: YuNet face")
    print("Press Q to exit.")
    print("No attendance records or images are saved.")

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
            detections = []

            for index, row in enumerate(rows):
                if float(row[12]) < config.person_score_threshold:
                    continue

                if not np.isfinite(row).all():
                    continue

                full_circle, upper_circle, points = draw_model_detection(
                    display,
                    row,
                    index,
                )

                detections.append({
                    "index": index,
                    "row": row,
                    "full_circle": full_circle,
                    "upper_circle": upper_circle,
                    "points": points,
                })

            for face_index, face in enumerate(faces):
                x, y, fw, fh = map(int, np.round(face[:4]))

                cv2.rectangle(
                    display,
                    (x, y),
                    (x + fw, y + fh),
                    (0, 0, 255),
                    2,
                )

                draw_text(
                    display,
                    f"FACE {face_index} {float(face[14]):.2f}",
                    (x, max(18, y - 7)),
                    (0, 0, 255),
                )

            draw_text(
                display,
                f"DETECTIONS:{len(detections)} FACES:{len(faces)}",
                (10, 25),
                (255, 255, 255),
            )

            draw_text(
                display,
                "Q = EXIT | DIAGNOSTIC ONLY",
                (10, height - 15),
                (0, 255, 255),
            )

            cv2.imshow(
                "Official MediaPipe Landmark Circles",
                display,
            )

            if now - last_report >= 1.0:
                last_report = now

                print("\n" + "=" * 65)
                print(
                    f"DETECTIONS={len(detections)} "
                    f"FACES={len(faces)}"
                )

                for item in detections:
                    index = item["index"]
                    row = item["row"]
                    points = item["points"]

                    print(f"\nDETECTION {index}")
                    print(
                        "  Detector box:",
                        tuple(round(float(v), 1) for v in row[:4]),
                    )

                    point_names = [
                        "HIP",
                        "FULL_BODY",
                        "SHOULDER",
                        "UPPER_BODY",
                    ]

                    for name, point in zip(point_names, points):
                        print(
                            f"  {name}: "
                            f"({point[0]:.1f}, {point[1]:.1f})"
                        )

                    for circle_name, circle in [
                        ("FULL_BODY", item["full_circle"]),
                        ("UPPER_BODY", item["upper_circle"]),
                    ]:
                        if circle is None:
                            print(f"  {circle_name} CIRCLE: INVALID")
                        else:
                            center, radius = circle
                            print(
                                f"  {circle_name} CIRCLE: "
                                f"center=({center[0]:.1f},{center[1]:.1f}) "
                                f"radius={radius:.1f}"
                            )

                    for face_index, face in enumerate(faces):
                        fx, fy, fw, fh = map(float, face[:4])
                        face_center = np.array(
                            [fx + fw / 2, fy + fh / 2],
                            dtype=np.float64,
                        )

                        print(
                            f"\n  FACE {face_index}: "
                            f"center=({face_center[0]:.1f},"
                            f"{face_center[1]:.1f}) "
                            f"size=({fw:.1f}x{fh:.1f}) "
                            f"confidence={float(face[14]):.3f}"
                        )

                        for circle_name, circle in [
                            ("FULL_BODY", item["full_circle"]),
                            ("UPPER_BODY", item["upper_circle"]),
                        ]:
                            if circle is None:
                                continue

                            center, radius = circle
                            distance = float(
                                np.linalg.norm(face_center - center)
                            )
                            ratio = distance / radius

                            print(
                                f"    {circle_name}: "
                                f"distance={distance:.1f}px "
                                f"radius={radius:.1f}px "
                                f"distance/radius={ratio:.3f} "
                                f"inside={ratio <= 1.0}"
                            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nDiagnostic stopped. No attendance records created.")


if __name__ == "__main__":
    main()
