"""Conservative four-way scene fallback for unresolved OCR/face orientation."""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parent / "orientation-models/coarse/orientation_model_v2.onnx"
MODEL_SHA256 = "cffe911c1dff47fbfbbd90110aaab9c07134645c460d35b3ae8832079bea91ba"
# Model classes describe corrective clockwise/no/half/counterclockwise turns.
CLASS_TO_CCW = (0, 270, 180, 90)
MIN_CONFIDENCE = .90


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort
    data = MODEL_PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Coarse orientation model checksum mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])


def consensus(logits):
    """Require every rotated analysis view to agree in source coordinates."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (4, 4) or not np.isfinite(logits).all():
        raise ValueError("Expected finite four-view/four-class orientation logits")
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    indices = probabilities.argmax(axis=1)
    corrections = [(k*90 + CLASS_TO_CCW[int(index)]) % 360
                   for k, index in enumerate(indices)]
    minimum = float(probabilities.max(axis=1).min())
    accepted = len(set(corrections)) == 1 and minimum >= MIN_CONFIDENCE
    return {"ccw": corrections[0] if accepted else None,
            "minimum_confidence": minimum,
            "source_corrections_ccw": corrections,
            "view_probabilities": probabilities.tolist()}


def scene_orientation(image):
    """Inspect resized copies only; never alter native pixels or crop geometry."""
    # Match the pinned model's validation transform: RGB, bilinear 416 square,
    # center 384 square, ImageNet normalization. No fine angle is estimated.
    rgb = Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
    analysis = rgb.resize((416, 416), Image.Resampling.BILINEAR).crop((16, 16, 400, 400))
    pixels = np.asarray(analysis, dtype=np.float32) / 255.
    mean = np.array([.485, .456, .406], np.float32)
    std = np.array([.229, .224, .225], np.float32)
    batch = np.stack([((np.rot90(pixels, k)-mean)/std).transpose(2, 0, 1)
                      for k in range(4)])
    session = _session()
    return consensus(session.run(None, {session.get_inputs()[0].name: batch})[0])
