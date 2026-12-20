from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.gate.vendor.mp_persondet import MPPersonDet

MODEL = ROOT / "models" / "person_detection_mediapipe_2023mar.onnx"


def show_outputs(title, names, outputs):
    print(f"\n========== {title} ==========")

    for index, (name, output) in enumerate(zip(names, outputs)):
        array = np.asarray(output)

        print(f"\nOutput {index}")
        print("Name:", name)
        print("Shape:", array.shape)
        print("Dtype:", array.dtype)

        if array.size:
            print("Min:", float(np.min(array)))
            print("Max:", float(np.max(array)))


def main():
    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    print("OpenCV:", cv2.__version__)
    print("ONNX Runtime:", ort.__version__)
    print("Model:", MODEL)

    detector = MPPersonDet(
        modelPath=str(MODEL),
        nmsThreshold=0.30,
        scoreThreshold=0.50,
        topK=5000,
        backendId=cv2.dnn.DNN_BACKEND_OPENCV,
        targetId=cv2.dnn.DNN_TARGET_CPU,
    )

    blob, pad_bias = detector._preprocess(frame)

    print("\nInput blob:", blob.shape)
    print("Padding bias:", pad_bias)

    # Inspect OpenCV DNN outputs.
    try:
        net = detector.model
        output_names = list(net.getUnconnectedOutLayersNames())

        print("\nOpenCV output names:", output_names)

        net.setInput(blob)
        opencv_outputs = net.forward(output_names)

        show_outputs(
            "OPENCV DNN RAW OUTPUTS",
            output_names,
            opencv_outputs,
        )
    except Exception as exc:
        print("\n[OPENCV ERROR]", repr(exc))

    # Inspect ONNX Runtime outputs using the same preprocessed input.
    try:
        session = ort.InferenceSession(
            str(MODEL),
            providers=["CPUExecutionProvider"],
        )

        input_info = session.get_inputs()[0]

        print("\nONNX input name:", input_info.name)
        print("ONNX input shape:", input_info.shape)

        output_info = session.get_outputs()

        print("\nONNX declared outputs:")

        for item in output_info:
            print(item.name, item.shape, item.type)

        ort_outputs = session.run(
            None,
            {input_info.name: blob.astype(np.float32)},
        )

        show_outputs(
            "ONNX RUNTIME RAW OUTPUTS",
            [item.name for item in output_info],
            ort_outputs,
        )

    except Exception as exc:
        print("\n[ONNX RUNTIME ERROR]", repr(exc))


if __name__ == "__main__":
    main()