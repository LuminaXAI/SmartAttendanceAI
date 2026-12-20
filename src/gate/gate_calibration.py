from dataclasses import replace
from math import hypot, isfinite
from pathlib import Path
import cv2

from src.gate.gate_config import GateConfig
from src.gate.crossing_detector import GateLine


def pixel_to_normalized(point, width, height):
    """Convert image pixel coordinates into normalized coordinates."""

    if width < 2 or height < 2:
        raise ValueError("Invalid frame dimensions.")

    if len(point) != 2:
        raise ValueError("Point must contain x and y.")

    x, y = float(point[0]), float(point[1])

    if not isfinite(x) or not isfinite(y):
        raise ValueError("Invalid point coordinates.")

    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Point is outside the camera frame.")

    return (
        x / (width - 1),
        y / (height - 1),
    )


def config_from_pixels(config, start, end, width, height):
    """Build a validated configuration using selected pixel points."""

    if hypot(
        end[0] - start[0],
        end[1] - start[1],
    ) < 20:
        raise ValueError("Gate line is too short. Select two distant points.")

    normalized_start = pixel_to_normalized(start, width, height)
    normalized_end = pixel_to_normalized(end, width, height)

    return replace(
        config,
        frame_width=width,
        frame_height=height,
        gate_start=normalized_start,
        gate_end=normalized_end,
    )


def direction_arrow(gate, direction, offset_px):
    """Return arrow endpoints representing ENTRY direction."""

    if direction not in ("A_TO_B", "B_TO_A"):
        raise ValueError("Invalid entry direction.")

    dx = gate.end[0] - gate.start[0]
    dy = gate.end[1] - gate.start[1]
    length = hypot(dx, dy)

    if length <= 0:
        raise ValueError("Invalid gate line.")

    # Positive signed-distance side is the left-hand normal.
    nx = -dy / length
    ny = dx / length

    midpoint = (
        (gate.start[0] + gate.end[0]) / 2,
        (gate.start[1] + gate.end[1]) / 2,
    )

    # A_TO_B: negative side -> positive side.
    if direction == "A_TO_B":
        sign = 1
    else:
        sign = -1

    start = (
        midpoint[0] - sign * nx * offset_px,
        midpoint[1] - sign * ny * offset_px,
    )

    end = (
        midpoint[0] + sign * nx * offset_px,
        midpoint[1] + sign * ny * offset_px,
    )

    return start, end


def main():
    root = Path(__file__).resolve().parents[2]

    config_path = root / "config" / "gates" / "main_entrance.json"

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    config = GateConfig.load(config_path)

    camera = cv2.VideoCapture(
        config.camera_source,
        cv2.CAP_DSHOW if isinstance(config.camera_source, int)
        else cv2.CAP_ANY,
    )

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera: {config.camera_source}"
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    points = []
    saved = False
    status_message = "Current configured line. Press C to select a new line."

    window = "SmartAttendanceAI - Gate Calibration"

    try:
        ok, initial_frame = camera.read()

        if not ok or initial_frame is None:
            raise RuntimeError("Could not read the initial camera frame.")

        height, width = initial_frame.shape[:2]

        # Load currently configured line as the initial selection.
        points = [
            (
                int(config.gate_start[0] * (width - 1)),
                int(config.gate_start[1] * (height - 1)),
            ),
            (
                int(config.gate_end[0] * (width - 1)),
                int(config.gate_end[1] * (height - 1)),
            ),
        ]

        def mouse_callback(event, x, y, flags, userdata):
            nonlocal status_message

            if event != cv2.EVENT_LBUTTONDOWN:
                return

            if len(points) >= 2:
                status_message = "Press C before choosing new points."
                return

            points.append((x, y))

            if len(points) == 1:
                status_message = "Start selected. Click the gate end."
            else:
                status_message = "Gate endpoints selected. Press S to save."

        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window, mouse_callback)

        print("\n========== GATE CALIBRATION ==========")
        print(f"Camera resolution: {width}x{height}")
        print(f"Configuration: {config_path}")
        print(f"Entry direction: {config.entry_direction}")
        print("\nC = Clear endpoints")
        print("D = Reverse entry direction")
        print("S = Save configuration")
        print("Q = Exit without saving")
        print("\nClick two points to define the gate line.")

        while True:
            ok, frame = camera.read()

            if not ok or frame is None:
                raise RuntimeError("Camera frame unavailable.")

            height, width = frame.shape[:2]

            if len(points) == 1:
                cv2.circle(frame, points[0], 7, (0, 255, 0), -1)

            elif len(points) == 2:
                start, end = points

                try:
                    candidate = config_from_pixels(
                        config,
                        start,
                        end,
                        width,
                        height,
                    )

                    gate = candidate.to_gate_line(width, height)

                    p1 = tuple(map(int, gate.start))
                    p2 = tuple(map(int, gate.end))

                    cv2.line(
                        frame,
                        p1,
                        p2,
                        (0, 255, 255),
                        3,
                    )

                    cv2.circle(frame, p1, 7, (0, 255, 0), -1)
                    cv2.circle(frame, p2, 7, (0, 0, 255), -1)

                    offset = max(30, min(width, height) * 0.12)

                    arrow_start, arrow_end = direction_arrow(
                        gate,
                        candidate.entry_direction,
                        offset,
                    )

                    cv2.arrowedLine(
                        frame,
                        tuple(map(lambda v: int(round(v)), arrow_start)),
                        tuple(map(lambda v: int(round(v)), arrow_end)),
                        (255, 255, 0),
                        3,
                        tipLength=0.25,
                    )

                    dx = gate.end[0] - gate.start[0]
                    dy = gate.end[1] - gate.start[1]
                    line_length = hypot(dx, dy)

                    nx = -dy / line_length
                    ny = dx / line_length

                    midpoint = (
                        (gate.start[0] + gate.end[0]) / 2,
                        (gate.start[1] + gate.end[1]) / 2,
                    )

                    side_distance = offset * 1.5

                    side_a = (
                        int(midpoint[0] - nx * side_distance),
                        int(midpoint[1] - ny * side_distance),
                    )

                    side_b = (
                        int(midpoint[0] + nx * side_distance),
                        int(midpoint[1] + ny * side_distance),
                    )

                    cv2.putText(
                        frame,
                        "SIDE A (-)",
                        side_a,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

                    cv2.putText(
                        frame,
                        "SIDE B (+)",
                        side_b,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

                except ValueError as exc:
                    status_message = str(exc)

            cv2.putText(
                frame,
                f"ENTRY: {config.entry_direction}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                "C: NEW LINE | D: FLIP | S: SAVE | Q: CANCEL",
                (15, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )

            cv2.putText(
                frame,
                status_message[:100],
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                print("\nCalibration cancelled. No changes saved.")
                break

            elif key in (ord("c"), ord("C")):
                points.clear()
                status_message = "Click the first gate endpoint."

            elif key in (ord("d"), ord("D")):
                direction = (
                    "B_TO_A"
                    if config.entry_direction == "A_TO_B"
                    else "A_TO_B"
                )

                config = replace(
                    config,
                    entry_direction=direction,
                )

                status_message = f"Entry direction changed to {direction}."

            elif key in (ord("s"), ord("S")):
                if len(points) != 2:
                    status_message = "Select exactly two endpoints before saving."
                    continue

                try:
                    candidate = config_from_pixels(
                        config,
                        points[0],
                        points[1],
                        width,
                        height,
                    )

                    candidate.save(config_path)

                    config = candidate
                    saved = True

                    print("\n========== CONFIGURATION SAVED ==========")
                    print(f"Path: {config_path}")
                    print(f"Entry direction: {config.entry_direction}")
                    print(f"Gate start: {config.gate_start}")
                    print(f"Gate end: {config.gate_end}")

                    break

                except (ValueError, OSError) as exc:
                    status_message = f"Save failed: {exc}"

    finally:
        camera.release()
        cv2.destroyAllWindows()

    if saved:
        print("\nGate calibration completed successfully.")
    else:
        print("\nOriginal configuration was preserved.")


if __name__ == "__main__":
    main()