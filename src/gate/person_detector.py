from pathlib import Path

import cv2
import numpy as np

from src.gate.vendor.mp_persondet import MPPersonDet


class PersonDetectorError(RuntimeError):
    pass


class PersonDetector:
    """
    Project-owned adapter for OpenCV Zoo MPPersonDet.

    Detects persons and returns:
        [x1, y1, x2, y2, landmark_1_x, landmark_1_y,
         landmark_2_x, landmark_2_y, landmark_3_x,
         landmark_3_y, landmark_4_x, landmark_4_y, score]

    Automatically resolves the ONNX output order by tensor shape.
    """

    def __init__(
        self,
        model_path,
        score_threshold=0.50,
        nms_threshold=0.30,
        top_k=5000,
    ):
        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        self.backend = MPPersonDet(
            modelPath=str(model_path),
            nmsThreshold=nms_threshold,
            scoreThreshold=score_threshold,
            topK=top_k,
            backendId=cv2.dnn.DNN_BACKEND_OPENCV,
            targetId=cv2.dnn.DNN_TARGET_CPU,
        )

        self.last_raw_output_shapes = None

    def infer(self, frame):
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR frame.")

        height, width = frame.shape[:2]

        if height < 2 or width < 2:
            raise ValueError("Frame dimensions are too small.")

        input_blob, pad_bias = self.backend._preprocess(frame)

        net = self.backend.model
        output_names = net.getUnconnectedOutLayersNames()

        net.setInput(input_blob)
        raw_outputs = net.forward(output_names)

        arrays = [
            np.asarray(output)
            for output in raw_outputs
        ]

        self.last_raw_output_shapes = [
            tuple(array.shape)
            for array in arrays
        ]

        regression_outputs = [
            array
            for array in arrays
            if (
                array.ndim == 3
                and array.shape[0] == 1
                and array.shape[-1] == 12
            )
        ]

        score_outputs = [
            array
            for array in arrays
            if (
                array.ndim == 3
                and array.shape[0] == 1
                and array.shape[-1] == 1
            )
        ]

        if len(regression_outputs) != 1 or len(score_outputs) != 1:
            raise PersonDetectorError(
                "Unexpected ONNX output layout. "
                f"Received: {self.last_raw_output_shapes}"
            )

        regression = regression_outputs[0]
        scores = score_outputs[0]

        if regression.shape[1] != scores.shape[1]:
            raise PersonDetectorError(
                "Inconsistent number of detection anchors."
            )

        # The upstream postprocessor expects:
        # output_blob[0] = box regression + landmarks (12 values)
        # output_blob[1] = confidence scores (1 value)
        corrected_outputs = [regression, scores]

        results = self.backend._postprocess(
            corrected_outputs,
            np.array([width, height]),
            pad_bias,
        )

        results = np.asarray(results, dtype=np.float32)

        if results.ndim != 2 or results.shape[1] != 13:
            raise PersonDetectorError(
                f"Unexpected processed result shape: {results.shape}"
            )

        if not np.isfinite(results).all():
            raise PersonDetectorError(
                "Detector returned non-finite results."
            )

        return results