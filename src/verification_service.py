import statistics
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from src.anti_spoofing import AntiSpoofingEngine
from src.liveness import LivenessChallenge
from src.liveness_camera_test import (
    get_head_ratio,
    get_blendshape_scores,
)
from src.recognition_test import (
    YUNET_PATH,
    SFACE_PATH,
    load_employee_templates,
    identify_employee,
)


class VerificationError(RuntimeError):
    pass


class VerificationService:
    """
    Combined employee verification prototype.

    Pipeline:
        YuNet -> MiniFASNetV2 -> MediaPipe Liveness -> SFace

    This service never writes attendance events or modifies the database.
    """

    PAD_WINDOW_SAMPLES = 10
    PAD_SAMPLE_INTERVAL = 0.12

    # Provisional thresholds only. Must be calibrated with real test data.
    PAD_MIN_MEDIAN_REAL = 0.50
    PAD_MIN_REAL_VOTE_RATE = 0.80

    CALIBRATION_FRAMES = 20
    CALIBRATION_MAX_SPREAD = 0.16

    MIN_FACE_CONFIDENCE = 0.85
    MIN_FACE_SIZE = 100

    FACE_LOST_RESET_FRAMES = 15

    TERMINAL_STATES = {
        "PAD_REJECTED",
        "UNKNOWN",
        "AMBIGUOUS",
        "VERIFIED",
        "ERROR",
    }

    def __init__(self):
        if not YUNET_PATH.is_file():
            raise FileNotFoundError(f"YuNet model missing: {YUNET_PATH}")

        if not SFACE_PATH.is_file():
            raise FileNotFoundError(f"SFace model missing: {SFACE_PATH}")

        print("[1/5] Initializing YuNet...")

        self.detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH),
            "",
            (320, 320),
            0.85,
            0.30,
            5000,
        )

        if self.detector is None:
            raise VerificationError("Could not initialize YuNet.")

        print("[2/5] Initializing SFace...")

        self.recognizer = cv2.FaceRecognizerSF.create(
            str(SFACE_PATH),
            "",
        )

        if self.recognizer is None:
            raise VerificationError("Could not initialize SFace.")

        print("[3/5] Initializing MiniFASNetV2...")

        self.pad_engine = AntiSpoofingEngine()

        print("[4/5] Loading encrypted employee templates...")

        self.templates = load_employee_templates()

        print("[5/5] Initializing MediaPipe FaceLandmarker...")

        model_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "face_landmarker.task"
        )

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Face Landmarker model missing: {model_path}"
            )

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path.resolve())
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=2,
            min_face_detection_confidence=0.65,
            min_face_presence_confidence=0.65,
            min_tracking_confidence=0.60,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )

        self.landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(options)
        )

        self.reset()

        print("\nVerification service initialized successfully.")
        print("Attendance recording is disabled.")

    def reset(self):
        """Start a fresh verification session."""

        self.state = "PAD_CHECK"
        self.message = "Starting passive anti-spoofing check."

        self.pad_samples = []
        self.last_pad_sample_time = 0.0
        self.last_pad_probabilities = None
        self.pad_metrics = None

        self.calibration = []
        self.challenge = None

        self.last_timestamp_ms = 0
        self.face_lost_frames = 0

        self.employee = None
        self.identity_score = None

    def close(self):
        """Release MediaPipe resources."""

        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()
            self.landmarker = None

    @staticmethod
    def _evaluate_pad_samples(samples):
        """
        Evaluate a temporal window of MiniFASNetV2 predictions.

        Class 1 is Real. Classes 0 and 2 are Fake.
        """

        values = np.asarray(samples, dtype=np.float64)

        if (
            values.ndim != 2
            or values.shape[1] != 3
            or len(values) == 0
            or not np.isfinite(values).all()
        ):
            raise VerificationError("Invalid PAD sample window.")

        medians = np.median(values, axis=0)
        predictions = np.argmax(values, axis=1)

        real_vote_rate = float(np.mean(predictions == 1))

        passed = (
            medians[1] >= VerificationService.PAD_MIN_MEDIAN_REAL
            and medians[1] > medians[0]
            and medians[1] > medians[2]
            and real_vote_rate
            >= VerificationService.PAD_MIN_REAL_VOTE_RATE
        )

        return {
            "passed": bool(passed),
            "median_probabilities": medians.tolist(),
            "real_vote_rate": real_vote_rate,
            "sample_count": int(len(values)),
            "provisional_thresholds": True,
        }

    def _response(self, status=None, message=None, bbox=None):
        instruction = None
        action = None

        if self.challenge is not None:
            instruction = self.challenge.instruction
            action = self.challenge.action

        return {
            "status": status or self.state,
            "message": message or self.message,
            "bbox": bbox,
            "pad_samples": len(self.pad_samples),
            "pad_required": self.PAD_WINDOW_SAMPLES,
            "pad_probabilities": self.last_pad_probabilities,
            "pad_metrics": self.pad_metrics,
            "calibration_samples": len(self.calibration),
            "calibration_required": self.CALIBRATION_FRAMES,
            "challenge_action": action,
            "challenge_instruction": instruction,
            "employee": self.employee,
            "identity_score": self.identity_score,
        }

    def _collect_pad(self, frame, bbox_xyxy):
        now = time.monotonic()

        if (
            now - self.last_pad_sample_time
            < self.PAD_SAMPLE_INTERVAL
        ):
            self.message = (
                f"PAD screening: "
                f"{len(self.pad_samples)}/{self.PAD_WINDOW_SAMPLES}"
            )
            return

        self.last_pad_sample_time = now

        result = self.pad_engine.predict(frame, bbox_xyxy)

        probabilities = np.asarray(
            result["probabilities"],
            dtype=np.float64,
        )

        if probabilities.shape != (3,) or not np.isfinite(probabilities).all():
            raise VerificationError("Invalid MiniFASNetV2 probabilities.")

        self.last_pad_probabilities = probabilities.tolist()
        self.pad_samples.append(probabilities.tolist())

        self.message = (
            f"PAD screening: "
            f"{len(self.pad_samples)}/{self.PAD_WINDOW_SAMPLES}"
        )

        if len(self.pad_samples) < self.PAD_WINDOW_SAMPLES:
            return

        self.pad_metrics = self._evaluate_pad_samples(
            self.pad_samples
        )

        if self.pad_metrics["passed"]:
            self.state = "CALIBRATING"
            self.calibration = []
            self.message = (
                "PAD screening passed provisionally. "
                "Keep your head facing forward."
            )
        else:
            self.state = "PAD_REJECTED"
            self.message = (
                "PAD screening rejected this session. "
                "Press R to retry."
            )

    def _run_liveness(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        timestamp = time.monotonic_ns() // 1_000_000

        timestamp = max(
            timestamp,
            self.last_timestamp_ms + 1,
        )

        self.last_timestamp_ms = timestamp

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp,
        )

        faces = result.face_landmarks

        if len(faces) != 1:
            self.message = (
                "MediaPipe must detect exactly one face. "
                "Keep one face in view."
            )
            return

        landmarks = faces[0]
        ratio = get_head_ratio(landmarks)

        if self.state == "CALIBRATING":
            self.calibration.append(ratio)

            self.message = (
                f"Neutral head calibration: "
                f"{len(self.calibration)}/{self.CALIBRATION_FRAMES}"
            )

            if len(self.calibration) >= self.CALIBRATION_FRAMES:
                spread = (
                    max(self.calibration)
                    - min(self.calibration)
                )

                if spread > self.CALIBRATION_MAX_SPREAD:
                    self.calibration = self.calibration[-5:]
                    self.message = (
                        "Head movement detected during calibration. "
                        "Keep your head steady."
                    )
                    return

                baseline = statistics.median(self.calibration)

                self.challenge = LivenessChallenge(
                    baseline_ratio=baseline
                )

                self.state = "CHALLENGE"

                self.message = self.challenge.instruction

                print(
                    "\nInteractive challenge:",
                    " -> ".join(self.challenge.challenge_order),
                )

            return

        if self.state != "CHALLENGE":
            return

        if not result.face_blendshapes:
            raise VerificationError(
                "MediaPipe blendshape output is unavailable."
            )

        scores = get_blendshape_scores(
            result.face_blendshapes[0]
        )

        if self.challenge.action == "blink":
            self.challenge.update_blink(
                scores["eyeBlinkLeft"],
                scores["eyeBlinkRight"],
            )

        elif self.challenge.action == "turn":
            self.challenge.update_head_ratio(ratio)

        if self.challenge.complete:
            self.state = "IDENTITY_CHECK"
            self.message = "Liveness challenge completed. Checking identity."
            return

        self.message = self.challenge.instruction

    def _verify_identity(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)
        feature = self.recognizer.feature(aligned)

        employee, score, result = identify_employee(
            feature,
            self.templates,
        )

        self.identity_score = float(score)

        if result == "MATCH":
            self.employee = {
                "id": None,
                "employee_code": employee["employee_code"],
                "full_name": employee["full_name"],
            }

            # Read-only lookup: employee identifiers are not written anywhere.
            self.state = "VERIFIED"
            self.message = (
                f"VERIFIED: {employee['full_name']} "
                f"({employee['employee_code']})"
            )

            print(f"\nIdentity verified: {self.message}")
            print("No attendance event was created.")

        elif result == "AMBIGUOUS":
            self.state = "AMBIGUOUS"
            self.message = (
                f"Ambiguous identity match ({score:.3f}). "
                "Verification denied."
            )

        else:
            self.state = "UNKNOWN"
            self.message = (
                f"Unknown employee ({score:.3f}). "
                "Verification denied."
            )

    def process_frame(self, frame):
        """
        Process one OpenCV BGR frame.

        Returns a verification status only.
        Never creates or updates attendance records.
        """

        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR frame.")

        height, width = frame.shape[:2]

        if height < 2 or width < 2:
            raise ValueError("Frame dimensions are too small.")

        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(frame)

        if faces is None or len(faces) == 0:
            if self.state in self.TERMINAL_STATES:
                self.reset()

            elif self.state == "PAD_CHECK":
                self.pad_samples.clear()
                self.last_pad_probabilities = None

            else:
                self.face_lost_frames += 1

                if self.face_lost_frames >= self.FACE_LOST_RESET_FRAMES:
                    self.reset()

            return self._response(
                status="NO_FACE",
                message="No face detected. Look at the camera.",
            )

        if len(faces) > 1:
            self.reset()

            return self._response(
                status="MULTIPLE_FACES",
                message="Multiple faces detected. Only one person is allowed.",
            )

        face = faces[0]

        x, y, box_width, box_height = map(float, face[:4])

        bbox = (
            max(0, int(x)),
            max(0, int(y)),
            min(width - 1, int(x + box_width)),
            min(height - 1, int(y + box_height)),
        )

        self.face_lost_frames = 0

        if self.state in self.TERMINAL_STATES:
            return self._response(bbox=bbox)

        confidence = float(face[-1])

        if (
            confidence < self.MIN_FACE_CONFIDENCE
            or box_width < self.MIN_FACE_SIZE
            or box_height < self.MIN_FACE_SIZE
        ):
            if self.state == "PAD_CHECK":
                self.pad_samples.clear()

            return self._response(
                status="MOVE_CLOSER",
                message="Move closer and face the camera directly.",
                bbox=bbox,
            )

        bbox_xyxy = (
            x,
            y,
            x + box_width,
            y + box_height,
        )

        try:
            if self.state == "PAD_CHECK":
                self._collect_pad(frame, bbox_xyxy)

            elif self.state in ("CALIBRATING", "CHALLENGE"):
                self._run_liveness(frame)

            elif self.state == "IDENTITY_CHECK":
                self._verify_identity(frame, face)

        except Exception as exc:
            self.state = "ERROR"
            self.message = f"Verification error: {exc}"
            print(f"\n[VERIFICATION ERROR] {exc}")

        return self._response(bbox=bbox)