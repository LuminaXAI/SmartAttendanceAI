from collections import deque
from dataclasses import dataclass
import math


class IdentityStabilizerError(ValueError):
    pass


@dataclass(frozen=True)
class IdentityDecision:
    track_id: object
    status: str
    employee_code: str | None
    full_name: str | None
    similarity: float | None
    matching_observations: int
    window_size: int


@dataclass(frozen=True)
class _Observation:
    result: str
    employee_code: str | None
    full_name: str | None
    similarity: float | None


class TrackIdentityStabilizer:
    """
    Stabilizes employee identity over multiple observations per Track ID.

    It is not a biometric liveness detector and does not record attendance.
    """

    def __init__(
        self,
        window_size=7,
        min_consistent=5,
        min_winner_margin=2,
    ):
        if (
            isinstance(window_size, bool)
            or not isinstance(window_size, int)
            or window_size < 3
        ):
            raise ValueError("window_size must be at least 3.")

        if (
            isinstance(min_consistent, bool)
            or not isinstance(min_consistent, int)
            or not 1 <= min_consistent <= window_size
        ):
            raise ValueError("Invalid min_consistent.")

        if (
            isinstance(min_winner_margin, bool)
            or not isinstance(min_winner_margin, int)
            or min_winner_margin < 1
        ):
            raise ValueError("Invalid min_winner_margin.")

        self.window_size = window_size
        self.min_consistent = min_consistent
        self.min_winner_margin = min_winner_margin

        self._observations = {}

    @staticmethod
    def _validate_track_id(track_id):
        try:
            hash(track_id)
        except TypeError as exc:
            raise IdentityStabilizerError(
                "Track ID must be hashable."
            ) from exc

    @staticmethod
    def _parse_observation(result, employee, similarity):
        allowed = {
            "MATCH",
            "UNKNOWN",
            "AMBIGUOUS",
            "INVALID",
            "NO_ASSOCIATION",
        }

        if result not in allowed:
            raise IdentityStabilizerError(
                f"Unsupported identity result: {result}"
            )

        if result != "MATCH":
            return _Observation(
                result=result,
                employee_code=None,
                full_name=None,
                similarity=None,
            )

        if not isinstance(employee, dict):
            raise IdentityStabilizerError(
                "Matched employee information is required."
            )

        employee_code = employee.get("employee_code")
        full_name = employee.get("full_name")

        if (
            not isinstance(employee_code, str)
            or not employee_code.strip()
        ):
            raise IdentityStabilizerError(
                "Invalid employee code."
            )

        if (
            not isinstance(full_name, str)
            or not full_name.strip()
        ):
            raise IdentityStabilizerError(
                "Invalid employee name."
            )

        if (
            isinstance(similarity, bool)
            or not isinstance(similarity, (int, float))
            or not math.isfinite(similarity)
            or not 0 <= similarity <= 1
        ):
            raise IdentityStabilizerError(
                "Invalid identity similarity."
            )

        return _Observation(
            result="MATCH",
            employee_code=employee_code,
            full_name=full_name,
            similarity=float(similarity),
        )

    def observe(
        self,
        track_id,
        *,
        result,
        employee=None,
        similarity=None,
    ):
        """
        Add one identity observation for a tracked person.

        result:
            MATCH, UNKNOWN, AMBIGUOUS, INVALID, NO_ASSOCIATION
        """

        self._validate_track_id(track_id)

        observation = self._parse_observation(
            result,
            employee,
            similarity,
        )

        history = self._observations.setdefault(
            track_id,
            deque(maxlen=self.window_size),
        )

        history.append(observation)

        counts = {}

        for item in history:
            if item.result == "MATCH":
                code = item.employee_code
                counts[code] = counts.get(code, 0) + 1

        ordered = sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0]),
        )

        latest = history[-1]

        if latest.result != "MATCH":
            return IdentityDecision(
                track_id=track_id,
                status=latest.result,
                employee_code=None,
                full_name=None,
                similarity=None,
                matching_observations=0,
                window_size=len(history),
            )

        winner_code, winner_count = (
            ordered[0] if ordered
            else (None, 0)
        )

        second_count = (
            ordered[1][1]
            if len(ordered) > 1
            else 0
        )

        latest_matches_winner = (
            latest.employee_code == winner_code
        )

        stable = (
            latest_matches_winner
            and winner_count >= self.min_consistent
            and winner_count - second_count
            >= self.min_winner_margin
        )

        if not stable:
            return IdentityDecision(
                track_id=track_id,
                status="IDENTITY_PENDING",
                employee_code=None,
                full_name=None,
                similarity=None,
                matching_observations=(
                    winner_count
                    if latest.employee_code == winner_code
                    else 0
                ),
                window_size=len(history),
            )

        winning_observations = [
            item
            for item in history
            if (
                item.result == "MATCH"
                and item.employee_code == winner_code
            )
        ]

        scores = [
            item.similarity
            for item in winning_observations
        ]

        middle = sorted(scores)
        median_similarity = middle[len(middle) // 2]

        return IdentityDecision(
            track_id=track_id,
            status="IDENTITY_STABLE",
            employee_code=latest.employee_code,
            full_name=latest.full_name,
            similarity=float(median_similarity),
            matching_observations=winner_count,
            window_size=len(history),
        )

    def forget(self, track_id):
        """Remove identity observations when a tracking ID expires."""
        return self._observations.pop(track_id, None) is not None

    def reset(self):
        self._observations.clear()

    def reset_track(self, track_id):
        return self.forget(track_id)