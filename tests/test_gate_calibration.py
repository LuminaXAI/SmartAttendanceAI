import pytest

from src.gate.gate_calibration import (
    pixel_to_normalized,
    config_from_pixels,
    direction_arrow,
)
from src.gate.gate_config import GateConfig


def test_pixel_coordinates_convert_to_normalized():
    result = pixel_to_normalized((320, 240), 640, 480)

    assert result == pytest.approx(
        (320 / 639, 240 / 479)
    )


def test_points_outside_image_are_rejected():
    with pytest.raises(ValueError):
        pixel_to_normalized((640, 100), 640, 480)


def test_calibration_creates_normalized_config():
    config = GateConfig()

    result = config_from_pixels(
        config,
        (320, 30),
        (320, 450),
        640,
        480,
    )

    assert result.gate_start == pytest.approx((320 / 639, 30 / 479))
    assert result.gate_end == pytest.approx((320 / 639, 450 / 479))


def test_short_gate_is_rejected():
    with pytest.raises(ValueError):
        config_from_pixels(
            GateConfig(),
            (100, 100),
            (105, 105),
            640,
            480,
        )


def test_a_to_b_arrow_points_from_negative_to_positive_side():
    from src.gate.crossing_detector import GateLine

    gate = GateLine(
        start=(100, 20),
        end=(100, 180),
        hysteresis_px=5,
    )

    start, end = direction_arrow(gate, "A_TO_B", 30)

    assert start[0] > end[0]


def test_b_to_a_arrow_reverses_direction():
    from src.gate.crossing_detector import GateLine

    gate = GateLine(
        start=(100, 20),
        end=(100, 180),
        hysteresis_px=5,
    )

    start, end = direction_arrow(gate, "B_TO_A", 30)

    assert start[0] < end[0]