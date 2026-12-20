import cv2
import mediapipe as mp
import numpy as np

import time
import statistics
from pathlib import Path

from src.liveness import LivenessChallenge


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "face_landmarker.task"

CAMERA_INDEX = 0
CALIBRATION_FRAMES = 20


def get_head_ratio(landmarks):
    """
    Estimate horizontal head movement using the nose
    relative to the two outer eye landmarks.

    This is a prototype movement signal, not an absolute yaw estimate.
    """

    if len(landmarks) < 264:
        raise ValueError("Insufficient face landmarks.")

    nose_x = landmarks[1].x
    eye_a = landmarks[33].x
    eye_b = landmarks[263].x

    eye_left = min(eye_a, eye_b)
    eye_right = max(eye_a, eye_b)

    eye_width = eye_right - eye_left

    if eye_width < 0.05:
        raise ValueError("Face is too small for head movement analysis.")

    return (nose_x - eye_left) / eye_width


def get_blendshape_scores(categories):
    scores = {}

    for item in categories:
        name = item.category_name
        scores[name] = float(item.score)

    required = {"eyeBlinkLeft", "eyeBlinkRight"}

    if not required.issubset(scores):
        raise RuntimeError(
            "Required eye blink blendshapes are missing."
        )

    return scores


def draw_status(frame, lines, color=(255, 255, 255)):
    y = 32

    for line in lines:
        cv2.putText(
            frame,
            line,
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )

        y += 30


def run():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Face Landmarker model missing: {MODEL_PATH}"
        )

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH.resolve())
        ),
        running_mode=RunningMode.VIDEO,
        num_faces=2,
        min_face_detection_confidence=0.65,
        min_face_presence_confidence=0.65,
        min_tracking_confidence=0.60,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
    )

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW,
    )

    if not camera.isOpened():
        raise RuntimeError("Could not open camera.")

    calibration = []
    challenge = None
    last_timestamp = 0
    face_lost_frames = 0

    print("\n========== LIVENESS CAMERA TEST ==========")
    print("Camera started.")
    print("Look directly at the camera to calibrate.")
    print("Press Q to exit.")
    print("Frames and face images are not saved.")

    try:
        with FaceLandmarker.create_from_options(options) as landmarker:

            while True:
                success, frame = camera.read()

                if not success or frame is None:
                    raise RuntimeError("Camera frame unavailable.")

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )

                timestamp = time.monotonic_ns() // 1_000_000

                timestamp = max(
                    timestamp,
                    last_timestamp + 1,
                )

                last_timestamp = timestamp

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp,
                )

                faces = result.face_landmarks
                face_count = len(faces)

                status_lines = []
                color = (0, 165, 255)

                if face_count == 0:
                    face_lost_frames += 1
                    status_lines = ["NO FACE DETECTED"]
                    color = (0, 0, 255)

                elif face_count > 1:
                    face_lost_frames += 1
                    status_lines = [
                        "MULTIPLE FACES DETECTED",
                        "ONLY ONE PERSON ALLOWED",
                    ]
                    color = (0, 165, 255)

                else:
                    face_lost_frames = 0
                    landmarks = faces[0]

                    xs = [point.x for point in landmarks]
                    ys = [point.y for point in landmarks]

                    x1 = int(max(0, min(xs) * frame.shape[1]))
                    y1 = int(max(0, min(ys) * frame.shape[0]))
                    x2 = int(min(1, max(xs)) * frame.shape[1])
                    y2 = int(min(1, max(ys)) * frame.shape[0])

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 200, 0),
                        2,
                    )

                    ratio = get_head_ratio(landmarks)

                    if challenge is None:
                        calibration.append(ratio)

                        status_lines = [
                            "NEUTRAL FACE CALIBRATION",
                            f"Frames: {len(calibration)}/{CALIBRATION_FRAMES}",
                            "Keep your head facing forward",
                        ]

                        color = (0, 200, 255)

                        if len(calibration) >= CALIBRATION_FRAMES:
                            baseline = statistics.median(calibration)

                            spread = max(calibration) - min(calibration)

                            if spread > 0.16:
                                calibration = calibration[-5:]
                                status_lines.append(
                                    "Keep your head steady and retry"
                                )
                            else:
                                challenge = LivenessChallenge(
                                    baseline_ratio=baseline
                                )

                                print("\nCalibration completed.")
                                print(
                                    "Challenge order:",
                                    " -> ".join(
                                        challenge.challenge_order
                                    ),
                                )

                    else:
                        if result.face_blendshapes:
                            scores = get_blendshape_scores(
                                result.face_blendshapes[0]
                            )

                            if challenge.action == "blink":
                                challenge.update_blink(
                                    scores["eyeBlinkLeft"],
                                    scores["eyeBlinkRight"],
                                )

                                status_lines = [
                                    "LIVENESS CHALLENGE",
                                    "BLINK BOTH EYES AND REOPEN",
                                    (
                                        f"Left: {scores['eyeBlinkLeft']:.2f} "
                                        f"Right: {scores['eyeBlinkRight']:.2f}"
                                    ),
                                ]

                            elif challenge.action == "turn":
                                challenge.update_head_ratio(ratio)

                                if challenge.first_turn_direction is None:
                                    instruction = "TURN HEAD TO ONE SIDE"
                                elif not challenge.center_returned:
                                    instruction = "RETURN HEAD TO CENTER"
                                else:
                                    instruction = "TURN TO THE OPPOSITE SIDE"

                                status_lines = [
                                    "LIVENESS CHALLENGE",
                                    instruction,
                                    f"Head ratio: {ratio:.3f}",
                                ]

                        else:
                            raise RuntimeError(
                                "Face blendshape output is unavailable."
                            )

                        if challenge.complete:
                            status_lines = [
                                "INTERACTIVE CHALLENGE COMPLETED",
                                "PROTOTYPE CHECK ONLY",
                            ]

                            color = (0, 200, 0)

                            print(
                                "\nInteractive challenge sequence completed."
                            )
                            print(
                                "This does not certify liveness or "
                                "presentation-attack resistance."
                            )

                            draw_status(
                                frame,
                                status_lines,
                                color,
                            )

                            cv2.imshow(
                                "SmartAttendanceAI - Liveness Test",
                                frame,
                            )

                            cv2.waitKey(1800)
                            break

                        color = (0, 200, 255)

                if face_lost_frames >= 15:
                    calibration = []
                    challenge = None
                    face_lost_frames = 0

                    status_lines = [
                        "FACE LOST",
                        "CALIBRATION RESET",
                        "LOOK AT THE CAMERA",
                    ]

                    color = (0, 0, 255)

                draw_status(
                    frame,
                    status_lines,
                    color,
                )

                cv2.putText(
                    frame,
                    "LIVENESS PROTOTYPE - Q: EXIT",
                    (15, frame.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )

                cv2.imshow(
                    "SmartAttendanceAI - Liveness Test",
                    frame,
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q")):
                    print("\nLiveness test cancelled.")
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\nTest interrupted.")
    except Exception as exc:
        print(f"\nLiveness test failed: {exc}")