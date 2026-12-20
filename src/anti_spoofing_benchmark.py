from pathlib import Path
from datetime import datetime
import csv
import time

import cv2
import numpy as np

from anti_spoofing import AntiSpoofingEngine


ROOT = Path(__file__).resolve().parents[1]
YUNET_PATH = ROOT / "models" / "face_detection_yunet_2026may.onnx"
OUTPUT_PATH = ROOT / "data" / "pad_benchmark_summary.csv"

CAMERA_INDEX = 0
TARGET_SAMPLES = 30
SAMPLE_INTERVAL = 0.20

CONDITIONS = {
    ord("1"): ("REAL_FACE", True),
    ord("2"): ("PHONE_PHOTO", False),
    ord("3"): ("PRINTED_PHOTO", False),
    ord("4"): ("PHONE_REPLAY_VIDEO", False),
}

CSV_FIELDS = [
    "timestamp",
    "condition",
    "samples",
    "correct_rate",
    "c0_mean",
    "c1_mean",
    "c2_mean",
    "c0_median",
    "c1_median",
    "c2_median",
    "pred_c0",
    "pred_c1",
    "pred_c2",
]


def save_summary(condition, expected_real, samples):
    values = np.asarray(samples, dtype=np.float64)

    predictions = np.argmax(values, axis=1)

    counts = [
        int(np.sum(predictions == index))
        for index in range(3)
    ]

    if expected_real:
        correct = predictions == 1
    else:
        correct = predictions != 1

    correct_rate = float(np.mean(correct))

    means = np.mean(values, axis=0)
    medians = np.median(values, axis=0)

    record = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "condition": condition,
        "samples": len(values),
        "correct_rate": round(correct_rate, 4),
        "c0_mean": round(float(means[0]), 5),
        "c1_mean": round(float(means[1]), 5),
        "c2_mean": round(float(means[2]), 5),
        "c0_median": round(float(medians[0]), 5),
        "c1_median": round(float(medians[1]), 5),
        "c2_median": round(float(medians[2]), 5),
        "pred_c0": counts[0],
        "pred_c1": counts[1],
        "pred_c2": counts[2],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    write_header = not OUTPUT_PATH.exists()

    with OUTPUT_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)

        if write_header:
            writer.writeheader()

        writer.writerow(record)

    print("\n========== TRIAL RESULT ==========")
    print(f"Condition: {condition}")
    print(f"Samples: {len(values)}")
    print(f"Correct classification rate: {correct_rate:.1%}")
    print(f"Mean probabilities: C0={means[0]:.4f}, "
          f"C1={means[1]:.4f}, C2={means[2]:.4f}")
    print(f"Median probabilities: C0={medians[0]:.4f}, "
          f"C1={medians[1]:.4f}, C2={medians[2]:.4f}")
    print(f"Predicted classes: C0={counts[0]}, "
          f"C1={counts[1]}, C2={counts[2]}")
    print(f"Saved aggregate report: {OUTPUT_PATH}")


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

    active = None
    last_result = None
    next_sample_at = 0.0

    print("\n========== PAD BENCHMARK ==========")
    print("1 = Real face")
    print("2 = Photo displayed on phone")
    print("3 = Printed photo")
    print("4 = Video replay on phone")
    print("Q = Quit")
    print("\nEach trial collects 30 valid face samples.")
    print("Only numerical results are saved. No images are saved.")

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

            if len(faces) == 1:
                face = faces[0]
                x, y, box_width, box_height = map(float, face[:4])

                bbox_xyxy = (
                    x,
                    y,
                    x + box_width,
                    y + box_height,
                )

                now = time.monotonic()

                should_sample = (
                    active is not None
                    and len(active["samples"]) < TARGET_SAMPLES
                    and now >= next_sample_at
                )

                if should_sample:
                    try:
                        result = engine.predict(frame, bbox_xyxy)
                        probabilities = result["probabilities"]

                        active["samples"].append(probabilities)
                        last_result = result
                        next_sample_at = now + SAMPLE_INTERVAL

                        print(
                            f"\r{active['condition']}: "
                            f"{len(active['samples'])}/{TARGET_SAMPLES}",
                            end="",
                            flush=True,
                        )

                    except Exception as exc:
                        print(f"\nInference error: {exc}")

                color = (255, 255, 0)

                if last_result is not None:
                    color = (
                        (0, 200, 0)
                        if last_result["label"] == "Real"
                        else (0, 0, 255)
                    )

                x1 = max(0, int(x))
                y1 = max(0, int(y))
                x2 = min(width - 1, int(x + box_width))
                y2 = min(height - 1, int(y + box_height))

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

            else:
                if len(faces) == 0:
                    status = "NO FACE - SHOW ONE FACE"
                else:
                    status = "MULTIPLE FACES - SHOW ONE"

                cv2.putText(
                    frame,
                    status,
                    (15, 40),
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

            if active is None:
                instruction = "1:REAL  2:PHONE PHOTO  3:PRINT  4:VIDEO"
                cv2.putText(
                    frame,
                    instruction,
                    (15, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1,
                )
            else:
                progress = len(active["samples"])

                cv2.putText(
                    frame,
                    f"{active['condition']}: {progress}/{TARGET_SAMPLES}",
                    (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

                if last_result is not None:
                    p = last_result["probabilities"]

                    cv2.putText(
                        frame,
                        f"C0:{p[0]:.3f} C1:{p[1]:.3f} C2:{p[2]:.3f}",
                        (15, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )

            cv2.putText(
                frame,
                "Q / ESC: EXIT",
                (width - 160, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow("SmartAttendanceAI - PAD Benchmark", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                if active is not None:
                    print("\nCurrent trial cancelled; incomplete samples discarded.")
                break

            if active is None and key in CONDITIONS:
                condition, expected_real = CONDITIONS[key]

                active = {
                    "condition": condition,
                    "expected_real": expected_real,
                    "samples": [],
                }

                last_result = None
                next_sample_at = 0.0

                print(f"\n\nStarting trial: {condition}")

            if active is not None:
                if len(active["samples"]) >= TARGET_SAMPLES:
                    print()
                    save_summary(
                        active["condition"],
                        active["expected_real"],
                        active["samples"],
                    )

                    active = None
                    last_result = None

                    print("\nReady for the next trial.")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("\nBenchmark stopped.")
        print(f"Report location: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()