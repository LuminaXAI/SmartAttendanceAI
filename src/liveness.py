import math
import random


BLINK_CLOSED_THRESHOLD = 0.65
BLINK_OPEN_THRESHOLD = 0.25

MIN_TURN_DELTA = 0.07
CENTER_TOLERANCE = 0.025


class LivenessChallenge:
    """
    Interactive prototype challenge.

    This is not a certified presentation-attack detector.
    """

    def __init__(self, baseline_ratio, challenge_order=None):
        if not math.isfinite(baseline_ratio):
            raise ValueError("Invalid baseline head position.")

        self.baseline_ratio = float(baseline_ratio)

        if challenge_order is None:
            challenge_order = ["blink", "turn"]
            random.SystemRandom().shuffle(challenge_order)

        if (
            len(challenge_order) != 2
            or set(challenge_order) != {"blink", "turn"}
        ):
            raise ValueError("Invalid challenge sequence.")

        self.challenge_order = list(challenge_order)
        self.index = 0

        self.blink_closed_seen = False

        self.first_turn_direction = None
        self.center_returned = False

    @property
    def complete(self):
        return self.index >= len(self.challenge_order)

    @property
    def action(self):
        if self.complete:
            return "complete"

        return self.challenge_order[self.index]

    @property
    def instruction(self):
        if self.complete:
            return "Challenge completed"

        if self.action == "blink":
            return "Blink both eyes, then open them"

        return (
            "Turn your head to one side, return to center, "
            "then turn to the opposite side"
        )

    def _advance(self):
        self.index += 1
        self.blink_closed_seen = False
        self.first_turn_direction = None
        self.center_returned = False

    def update_blink(self, left_score, right_score):
        if self.complete or self.action != "blink":
            return self.complete

        if not (
            math.isfinite(left_score)
            and math.isfinite(right_score)
        ):
            return False

        # Both eyes must close.
        if (
            left_score >= BLINK_CLOSED_THRESHOLD
            and right_score >= BLINK_CLOSED_THRESHOLD
        ):
            self.blink_closed_seen = True

        # Both eyes must reopen after a detected closure.
        elif (
            self.blink_closed_seen
            and left_score <= BLINK_OPEN_THRESHOLD
            and right_score <= BLINK_OPEN_THRESHOLD
        ):
            self._advance()

        return self.complete

    def update_head_ratio(self, ratio):
        if self.complete or self.action != "turn":
            return self.complete

        if not math.isfinite(ratio):
            return False

        delta = float(ratio) - self.baseline_ratio

        # Detect the first movement away from the neutral position.
        if self.first_turn_direction is None:
            if abs(delta) >= MIN_TURN_DELTA:
                self.first_turn_direction = (
                    1 if delta > 0 else -1
                )

            return False

        # Require an actual return to the calibrated center.
        if not self.center_returned:
            if abs(delta) <= CENTER_TOLERANCE:
                self.center_returned = True

            return False

        # Require movement in the opposite direction.
        if (
            delta * self.first_turn_direction
            <= -MIN_TURN_DELTA
        ):
            self._advance()

        return self.complete