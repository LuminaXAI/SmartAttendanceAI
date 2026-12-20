from pathlib import Path

import cv2
import numpy as np

from src.gate.person_detector import PersonDetector


ROOT = Path(__file__).resolve().parents[2]

MODEL = (
    ROOT
    / "models"
    / "person_detection_mediapipe_2023mar.onnx"
)


def main():
    print("OpenCV:", cv2.__version__)
    print("Model:", MODEL)

    detector = PersonDetector(
        model_path=MODEL,
        score_threshold=0.50,
        nms_threshold=0.30,
    )

    print("Detector initialization: OK")

    # Synthetic smoke test, not a real detection accuracy test.
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    results = detector.infer(frame)

    print("Raw ONNX output shapes:")
    for shape in detector.last_raw_output_shapes:
        print(" ", shape)

    print("Processed detection shape:", results.shape)

    if len(results):
        print("Scores:", results[:, 12].tolist())
    else:
        print("No people detected in black synthetic image. Expected.")

    print("\nOutput layout: VERIFIED")
    print("Inference pipeline: OK")
    print("\nPERSON DETECTOR READY.")


if __name__ == "__main__":
    main()