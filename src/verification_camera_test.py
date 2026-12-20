import cv2

from src.verification_service import VerificationService


def status_color(status):
    if status == "VERIFIED":
        return (0, 200, 0)

    if status in ("PAD_REJECTED", "UNKNOWN", "AMBIGUOUS", "ERROR"):
        return (0, 0, 255)

    if status == "MULTIPLE_FACES":
        return (0, 165, 255)

    return (0, 200, 255)


def main():
    print("\n========== SMART ATTENDANCE VERIFICATION ==========")

    service = VerificationService()

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        service.close()
        raise RuntimeError("Could not open camera 0.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nCamera started.")
    print("Q = Quit")
    print("R = Reset verification session")
    print("No attendance events will be created.")

    previous_status = None

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError("Could not read camera frame.")

            result = service.process_frame(frame)

            status = result["status"]
            color = status_color(status)

            if status != previous_status:
                print(f"\n[{status}] {result['message']}")
                previous_status = status

            if result["bbox"] is not None:
                x1, y1, x2, y2 = result["bbox"]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

            lines = [
                f"STATUS: {status}",
                result["message"],
            ]

            probabilities = result["pad_probabilities"]

            if probabilities is not None:
                lines.append(
                    "PAD "
                    f"C0:{probabilities[0]:.3f} "
                    f"C1:{probabilities[1]:.3f} "
                    f"C2:{probabilities[2]:.3f}"
                )

            if status == "PAD_CHECK":
                lines.append(
                    f"PAD samples: "
                    f"{result['pad_samples']}/{result['pad_required']}"
                )

            if status == "CALIBRATING":
                lines.append(
                    f"Calibration: "
                    f"{result['calibration_samples']}/"
                    f"{result['calibration_required']}"
                )

            if status == "CHALLENGE":
                instruction = result["challenge_instruction"]

                if instruction:
                    lines.append(f"DO THIS: {instruction}")

            if result["pad_metrics"] is not None:
                metrics = result["pad_metrics"]

                lines.append(
                    f"PAD real vote: {metrics['real_vote_rate']:.2%}"
                )

            if result["identity_score"] is not None:
                lines.append(
                    f"SFace similarity: {result['identity_score']:.3f}"
                )

            if result["employee"] is not None:
                lines.append(
                    "EMPLOYEE: "
                    f"{result['employee']['employee_code']} | "
                    f"{result['employee']['full_name']}"
                )

            if status in service.TERMINAL_STATES:
                lines.append("Press R to start a new verification.")

            y = 30

            for line in lines:
                cv2.putText(
                    frame,
                    line[:100],
                    (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )

                y += 27

            cv2.putText(
                frame,
                "Q: EXIT | R: RESET | ATTENDANCE DISABLED",
                (15, frame.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )

            cv2.imshow(
                "SmartAttendanceAI - Integrated Verification",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("r"), ord("R")):
                service.reset()
                previous_status = None
                print("\nVerification session reset.")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        service.close()

    print("\nVerification camera test stopped.")
    print("No attendance events were created.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest interrupted.")
    except Exception as exc:
        print(f"\nVerification test failed: {exc}")