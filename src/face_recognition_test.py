import os
os.environ["OPENCV_FORCE_DNN_ENGINE"] = "4"

from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

YUNET = MODEL_DIR / "face_detection_yunet_2026may.onnx"
SFACE = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

COSINE_THRESHOLD = 0.363

def main():
    for model in (YUNET, SFACE):
        if not model.is_file():
            print(f"[ERROR] Model missing: {model}")
            return 1

    print("Initializing YuNet...")
    detector = cv2.FaceDetectorYN.create(
        str(YUNET), "", (320, 320), 0.85, 0.30, 5000
    )

    print("Initializing SFace...")
    recognizer = cv2.FaceRecognizerSF.create(
        str(SFACE), ""
    )

    if detector is None or recognizer is None:
        print("[ERROR] Could not initialize AI models.")
        return 1

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("[ERROR] Camera unavailable.")
        return 1

    reference_feature = None

    print("\n====================================")
    print(" SMART ATTENDANCE AI - FACE TEST")
    print("====================================")
    print("E = Register a temporary test face")
    print("C = Clear temporary registration")
    print("Q = Exit")
    print("No biometric data is saved to disk.")
    print("====================================\n")

    try:
        while True:
            ok, frame = camera.read()

            if not ok:
                print("[ERROR] Camera frame unavailable.")
                break

            source_frame = frame.copy()
            height, width = frame.shape[:2]

            detector.setInputSize((width, height))

            _, faces = detector.detect(source_frame)

            if faces is None:
                faces = []

            results = []

            # Process each detected face.
            for face in faces:
                x, y, w, h = face[:4].astype(int)

                aligned = recognizer.alignCrop(
                    source_frame, face[:-1]
                )

                feature = recognizer.feature(aligned)

                label = "UNREGISTERED"
                score = None

                if reference_feature is not None:
                    result = recognizer.match(
                        reference_feature,
                        feature,
                        0
                    )

                    score = float(
                        np.asarray(result).reshape(-1)[0]
                    )

                    if score >= COSINE_THRESHOLD:
                        label = "TEST PERSON"
                    else:
                        label = "UNKNOWN"

                results.append((x, y, w, h, label, score))

            # Draw results.
            for x, y, w, h, label, score in results:
                matched = label == "TEST PERSON"

                color = (0, 255, 0) if matched else (0, 0, 255)

                cv2.rectangle(
                    frame, (x, y), (x+w, y+h), color, 2
                )

                text = label

                if score is not None:
                    text += f" ({score:.3f})"

                cv2.putText(
                    frame,
                    text,
                    (x, max(y-10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

            status = (
                "REGISTERED - TEMPORARY"
                if reference_feature is not None
                else "PRESS E TO REGISTER TEST FACE"
            )

            cv2.putText(
                frame,
                status,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Detected faces: {len(faces)}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "SmartAttendance AI - Recognition Test",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("e"):
                if len(faces) != 1:
                    print(
                        "[WARNING] Keep exactly one face "
                        "visible to register."
                    )
                    continue

                aligned = recognizer.alignCrop(
                    source_frame, faces[0][:-1]
                )

                reference_feature = recognizer.feature(aligned)

                print(
                    "[SUCCESS] Temporary face registered "
                    "in memory only."
                )

            elif key == ord("c"):
                reference_feature = None
                print("[INFO] Temporary registration cleared.")

    except cv2.error as error:
        print(f"\n[OPENCV ERROR]\n{error}")
        return 1

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nTest finished. Temporary biometric data discarded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
