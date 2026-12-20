from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class AntiSpoofingError(RuntimeError):
    pass


class AntiSpoofingEngine:
    """
    MiniFASNetV2 passive face anti-spoofing inference.

    Input frame: OpenCV BGR image.
    Bounding box: [x1, y1, x2, y2].
    Output label: Real or Fake.
    """

    REAL_CLASS_INDEX = 1
    CROP_SCALE = 2.7

    def __init__(self, model_path=None):
        project_root = Path(__file__).resolve().parents[1]

        if model_path is None:
            model_path = project_root / "models" / "MiniFASNetV2.onnx"

        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MiniFASNetV2 model not found: {self.model_path}"
            )

        try:
            self.session = ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise AntiSpoofingError(
                f"Could not initialize MiniFASNetV2: {exc}"
            ) from exc

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        if len(inputs) != 1 or len(outputs) != 1:
            raise AntiSpoofingError(
                "Unexpected ONNX model input/output configuration."
            )

        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

        input_shape = inputs[0].shape

        if len(input_shape) != 4 or input_shape[1] != 3:
            raise AntiSpoofingError(
                f"Unexpected model input shape: {input_shape}"
            )

        height, width = input_shape[2], input_shape[3]

        if not isinstance(height, int) or not isinstance(width, int):
            raise AntiSpoofingError(
                f"Dynamic image dimensions are not supported: {input_shape}"
            )

        self.input_size = (width, height)

        output_shape = outputs[0].shape

        if len(output_shape) != 2 or output_shape[-1] != 3:
            raise AntiSpoofingError(
                f"Expected three output classes, got: {output_shape}"
            )

    @staticmethod
    def _validate_bbox(bbox_xyxy):
        if len(bbox_xyxy) != 4:
            raise ValueError("Bounding box must contain four coordinates.")

        values = np.asarray(bbox_xyxy, dtype=np.float64)

        if not np.all(np.isfinite(values)):
            raise ValueError("Bounding box contains invalid coordinates.")

        x1, y1, x2, y2 = values.tolist()

        x = int(x1)
        y = int(y1)
        width = int(x2 - x1)
        height = int(y2 - y1)

        if width <= 0 or height <= 0:
            raise ValueError("Bounding box has invalid dimensions.")

        return [x, y, width, height]

    def _crop_face(self, frame, bbox_xywh):
        source_height, source_width = frame.shape[:2]
        x, y, box_width, box_height = bbox_xywh

        scale = min(
            (source_height - 1) / box_height,
            (source_width - 1) / box_width,
            self.CROP_SCALE,
        )

        new_width = box_width * scale
        new_height = box_height * scale

        center_x = x + box_width / 2
        center_y = y + box_height / 2

        x1 = max(0, int(center_x - new_width / 2))
        y1 = max(0, int(center_y - new_height / 2))
        x2 = min(source_width - 1, int(center_x + new_width / 2))
        y2 = min(source_height - 1, int(center_y + new_height / 2))

        if x2 < x1 or y2 < y1:
            raise ValueError("Face crop is outside the image.")

        crop = frame[y1:y2 + 1, x1:x2 + 1]

        if crop.size == 0:
            raise ValueError("Face crop is empty.")

        return cv2.resize(crop, self.input_size)

    @staticmethod
    def _softmax(logits):
        values = logits - np.max(logits, axis=1, keepdims=True)
        exp_values = np.exp(values)
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def predict(self, frame, bbox_xyxy):
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Frame must be a three-channel BGR image.")

        if frame.shape[0] < 2 or frame.shape[1] < 2:
            raise ValueError("Frame dimensions are too small.")

        bbox_xywh = self._validate_bbox(bbox_xyxy)

        face = self._crop_face(frame, bbox_xywh)

        tensor = face.astype(np.float32)
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)

        outputs = self.session.run(
            [self.output_name],
            {self.input_name: tensor},
        )

        logits = np.asarray(outputs[0], dtype=np.float64)

        if logits.shape != (1, 3):
            raise AntiSpoofingError(
                f"Unexpected inference output shape: {logits.shape}"
            )

        if not np.all(np.isfinite(logits)):
            raise AntiSpoofingError("Model returned non-finite values.")

        probabilities = self._softmax(logits)[0]

        class_index = int(np.argmax(probabilities))
        label = (
            "Real"
            if class_index == self.REAL_CLASS_INDEX
            else "Fake"
        )

        return {
            "label": label,
            "score": float(probabilities[class_index]),
            "class_index": class_index,
            "probabilities": probabilities.tolist(),
            "bbox": bbox_xywh,
        }
