from dataclasses import dataclass
from datetime import datetime
import math

from sqlalchemy.orm import Session

from src.attendance_service import record_attendance_event
from src.gate.crossing_detector import GateCrossing


class GateAttendanceBridgeError(ValueError):
    pass


@dataclass(frozen=True)
class GateAttendanceReceipt:
    event_id: int
    employee_code: str
    track_id: int | str
    event_type: str
    decision_status: str
    duplicate: bool


class GateAttendanceBridge:
    """
    Converts a verified gate crossing into a database attendance event.

    Version 1 is REVIEW-ONLY:
    every event is saved with decision_status='needs_review'.

    This prevents unvalidated biometric/PAD results from being
    automatically accepted for payroll.
    """

    PAD_MIN_SAMPLES = 10
    PAD_MIN_REAL_VOTE_RATE = 0.80
    MIN_IDENTITY_SCORE = 0.50

    def __init__(self, *, entry_direction="A_TO_B"):
        if entry_direction not in ("A_TO_B", "B_TO_A"):
            raise GateAttendanceBridgeError(
                "Invalid configured entry direction."
            )

        self.entry_direction = entry_direction

    def _event_type(self, direction):
        if direction not in ("A_TO_B", "B_TO_A"):
            raise GateAttendanceBridgeError(
                f"Unsupported gate direction: {direction}"
            )

        if direction == self.entry_direction:
            return "check_in"

        return "check_out"

    @staticmethod
    def _validate_timestamp(value):
        if not isinstance(value, datetime):
            raise GateAttendanceBridgeError(
                "Event timestamp must be a datetime."
            )

        if value.tzinfo is None or value.utcoffset() is None:
            raise GateAttendanceBridgeError(
                "Event timestamp must include timezone information."
            )

    def _validate_verification(
        self,
        crossing,
        verification,
    ):
        if not isinstance(crossing, GateCrossing):
            raise GateAttendanceBridgeError(
                "A confirmed GateCrossing object is required."
            )

        if not isinstance(verification, dict):
            raise GateAttendanceBridgeError(
                "Verification result must be a dictionary."
            )

        if verification.get("status") != "VERIFIED":
            raise GateAttendanceBridgeError(
                "Identity verification has not succeeded."
            )

        # The track and verified face must belong to the same person.
        verified_track_id = verification.get("track_id")

        if verified_track_id is None:
            raise GateAttendanceBridgeError(
                "Verified Track ID is missing. "
                "Face-to-person association is required."
            )

        if verified_track_id != crossing.track_id:
            raise GateAttendanceBridgeError(
                "Verified face does not match the crossing Track ID."
            )

        employee = verification.get("employee")

        if not isinstance(employee, dict):
            raise GateAttendanceBridgeError(
                "Verified employee data is missing."
            )

        employee_code = employee.get("employee_code")

        if (
            not isinstance(employee_code, str)
            or not employee_code.strip()
        ):
            raise GateAttendanceBridgeError(
                "Verified employee code is invalid."
            )

        # SFace score is a similarity score, not a calibrated probability.
        identity_score = verification.get("identity_score")

        if (
            isinstance(identity_score, bool)
            or not isinstance(identity_score, (int, float))
            or not math.isfinite(identity_score)
            or not self.MIN_IDENTITY_SCORE <= identity_score <= 1.0
        ):
            raise GateAttendanceBridgeError(
                "Identity similarity score is below the required threshold."
            )

        # PAD must pass the current provisional screening.
        pad_metrics = verification.get("pad_metrics")

        if not isinstance(pad_metrics, dict):
            raise GateAttendanceBridgeError(
                "PAD metrics are missing."
            )

        if pad_metrics.get("passed") is not True:
            raise GateAttendanceBridgeError(
                "Passive anti-spoofing screening did not pass."
            )

        sample_count = pad_metrics.get("sample_count")

        if (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or sample_count < self.PAD_MIN_SAMPLES
        ):
            raise GateAttendanceBridgeError(
                "Insufficient PAD samples."
            )

        real_vote_rate = pad_metrics.get("real_vote_rate")

        if (
            isinstance(real_vote_rate, bool)
            or not isinstance(real_vote_rate, (int, float))
            or not math.isfinite(real_vote_rate)
            or not self.PAD_MIN_REAL_VOTE_RATE <= real_vote_rate <= 1.0
        ):
            raise GateAttendanceBridgeError(
                "PAD real vote rate is insufficient."
            )

        median_probabilities = pad_metrics.get(
            "median_probabilities"
        )

        if (
            not isinstance(median_probabilities, (list, tuple))
            or len(median_probabilities) != 3
        ):
            raise GateAttendanceBridgeError(
                "Invalid PAD class probabilities."
            )

        if any(
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not 0.0 <= p <= 1.0
            for p in median_probabilities
        ):
            raise GateAttendanceBridgeError(
                "PAD probabilities contain invalid values."
            )

        c0, c1, c2 = median_probabilities

        if c1 < 0.50 or c1 <= c0 or c1 <= c2:
            raise GateAttendanceBridgeError(
                "PAD real class is not the dominant class."
            )

        # The interactive challenge must have completed.
        if verification.get("challenge_action") != "complete":
            raise GateAttendanceBridgeError(
                "Interactive liveness challenge is incomplete."
            )

        return employee_code, float(identity_score)

    def record_crossing(
        self,
        db: Session,
        *,
        crossing: GateCrossing,
        verification: dict,
        occurred_at_utc: datetime,
        camera_id: str,
    ) -> GateAttendanceReceipt:
        """
        Save a confirmed crossing as a pending-review attendance event.

        occurred_at_utc must be a wall-clock datetime, not the monotonic
        timestamp stored inside GateCrossing.
        """

        if not isinstance(db, Session):
            raise TypeError("db must be a SQLAlchemy Session.")

        self._validate_timestamp(occurred_at_utc)

        if (
            not isinstance(camera_id, str)
            or not camera_id.strip()
            or len(camera_id) > 60
        ):
            raise GateAttendanceBridgeError(
                "Invalid camera_id."
            )

        employee_code, identity_score = self._validate_verification(
            crossing,
            verification,
        )

        event_type = self._event_type(crossing.direction)

        try:
            event, duplicate = record_attendance_event(
                db,
                employee_code=employee_code,
                event_type=event_type,
                occurred_at_utc=occurred_at_utc,
                confidence=identity_score,
                camera_id=camera_id,
                decision_status="needs_review",
            )

            return GateAttendanceReceipt(
                event_id=event.id,
                employee_code=employee_code,
                track_id=crossing.track_id,
                event_type=event.event_type,
                decision_status=event.decision_status,
                duplicate=duplicate,
            )

        except Exception:
            db.rollback()
            raise