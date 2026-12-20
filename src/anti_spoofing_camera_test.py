from pathlib import Path
import time

import cv2

from anti_spoofing import AntiSpoofingEngine


ROOT = Path(__file__).resolve().parents[1]
YUNET_PATH = ROOT / "models" / "face_detection_yunet_2026may.onnx"
CAMERA_INDEX = 0


def main():
    if not YUNET_PATH.is_file():
        raise FileNotFoundError(f"YuNet model not found: {YUNET_PATH}")

    print("Initializing YuNet...")
    detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.85,
        0.30,
        5000,
    )

    print("Initializing MiniFASNetV2...")
    engine = AntiSpoofingEngine()

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Could not open camera 0.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nCamera started.")
    print("Show one face to the camera.")
    print("Press Q or ESC to quit.\n")

    last_report_time = 0.0
    last_error = None

    try:
        while True:
            ok, frame = camera.read()

            if not ok or frame is None:
                raise RuntimeError("Could not read camera frame.")

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            if faces is None:
                faces = []

            if len(faces) == 0:
                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            elif len(faces) > 1:
                cv2.putText(
                    frame,
                    "MULTIPLE FACES - SHOW ONE PERSON",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2,
                )

                for face in faces:
                    x, y, w, h = face[:4]
                    cv2.rectangle(
                        frame,
                        (int(x), int(y)),
                        (int(x + w), int(y + h)),
                        (0, 165, 255),
                        2,
                    )

            else:
                face = faces[0]

                x, y, box_width, box_height = map(float, face[:4])

                # Convert YuNet XYWH to AntiSpoofingEngine XYXY.
                bbox_xyxy = (
                    x,
                    y,
                    x + box_width,
                    y + box_height,
                )

                try:
                    result = engine.predict(frame, bbox_xyxy)
                    last_error = None

                    x1 = max(0, int(x))
                    y1 = max(0, int(y))
                    x2 = min(width - 1, int(x + box_width))
                    y2 = min(height - 1, int(y + box_height))

                    is_real = result["label"] == "Real"
                    color = (0, 200, 0) if is_real else (0, 0, 255)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2,
                    )

                    score = result["score"]
                    label = result["label"]

                    cv2.putText(
                        frame,
                        f"MiniFASNetV2: {label} ({score:.3f})",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        color,
                        2,
                    )

                    probabilities = result["probabilities"]

                    probability_text = (
                        f"C0: {probabilities[0]:.3f}  "
                        f"C1: {probabilities[1]:.3f}  "
                        f"C2: {probabilities[2]:.3f}"
                    )

                    cv2.putText(
                        frame,
                        probability_text,
                        (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )

                    now = time.monotonic()

                    if now - last_report_time >= 1.5:
                        print(
                            f"PAD: {label} | "
                            f"Score: {score:.4f} | "
                            f"Class: {result['class_index']} | "
                            f"Probabilities: "
                            f"{[round(p, 4) for p in probabilities]}"
                        )
                        last_report_time = now

                except Exception as exc:
                    last_error = str(exc)

                    cv2.putText(
                        frame,
                        "INFERENCE ERROR",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                    if last_error:
                        print(f"[ERROR] {last_error}")
                        last_error = None

            cv2.putText(
                frame,
                "Q / ESC: EXIT",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow("SmartAttendanceAI - Anti-Spoofing Test", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("\nCamera test stopped.")


if __name__ == "__main__":
    main()