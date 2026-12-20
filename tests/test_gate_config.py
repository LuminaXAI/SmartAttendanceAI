import json

import pytest

from src.gate.gate_config import GateConfig


def test_default_configuration():
    config = GateConfig()

    assert config.camera_source == 0
    assert config.entry_direction == "A_TO_B"
    assert config.confirm_frames == 3


def test_normalized_coordinates_convert_to_pixels():
    config = GateConfig()

    line = config.to_gate_line(1280, 720)

    assert line.start == pytest.approx((640, 72))
    assert line.end == pytest.approx((640, 648))
    assert line.hysteresis_px == pytest.approx(14.4)


def test_direction_maps_to_entry():
    config = GateConfig(entry_direction="A_TO_B")

    assert config.attendance_direction("A_TO_B") == "ENTRY"
    assert config.attendance_direction("B_TO_A") == "EXIT"


def test_reverse_direction_maps_to_entry():
    config = GateConfig(entry_direction="B_TO_A")

    assert config.attendance_direction("B_TO_A") == "ENTRY"
    assert config.attendance_direction("A_TO_B") == "EXIT"


def test_crossing_detector_uses_gate_configuration():
    config = GateConfig(confirm_frames=4)

    detector = config.build_crossing_detector(640, 480)

    assert detector.confirm_frames == 4
    assert detector.gate.start == pytest.approx((320, 48))


def test_person_tracker_uses_frame_relative_distance():
    config = GateConfig(frame_width=640, frame_height=480)

    tracker = config.build_person_tracker()

    assert tracker.max_center_distance_px == pytest.approx(150)
    assert tracker.max_missed_frames == 12


def test_save_and_load_round_trip(tmp_path):
    config = GateConfig(
        camera_source=2,
        entry_direction="B_TO_A",
        gate_start=(0.45, 0.12),
        gate_end=(0.55, 0.88),
    )

    path = tmp_path / "branch_01.json"

    config.save(path)
    loaded = GateConfig.load(path)

    assert loaded == config


def test_unknown_fields_are_rejected():
    data = GateConfig().to_dict()
    data["unexpected_value"] = 123

    with pytest.raises(ValueError):
        GateConfig.from_dict(data)


def test_invalid_direction_is_rejected():
    with pytest.raises(ValueError):
        GateConfig(entry_direction="LEFT_TO_RIGHT")


def test_degenerate_gate_is_rejected():
    with pytest.raises(ValueError):
        GateConfig(
            gate_start=(0.5, 0.5),
            gate_end=(0.5, 0.5),
        )


def test_invalid_normalized_coordinate_is_rejected():
    with pytest.raises(ValueError):
        GateConfig(gate_start=(1.2, 0.1))


def test_invalid_confirm_frames_is_rejected():
    with pytest.raises(ValueError):
        GateConfig(confirm_frames=1)


def test_invalid_camera_source_is_rejected():
    with pytest.raises(ValueError):
        GateConfig(camera_source=-1)


def test_invalid_json_root_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")

    with pytest.raises(ValueError):
        GateConfig.load(path)