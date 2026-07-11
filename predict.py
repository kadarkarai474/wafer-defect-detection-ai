"""Independent inference API for the WaferVision AI model.

Exposes a single-image prediction function that loads the trained model
once (module-level cache) and returns a plain Python dictionary. This
module has no dependency on the training loop and can be imported
standalone by a downstream application.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

import config
import utils

logger = utils.get_logger(__name__)

# Module-level cache so the (potentially large) model is loaded from disk
# only once per process, regardless of how many times predict() is called.
_model: Optional[tf.keras.Model] = None
_class_names: Optional[list[str]] = None


def _get_model() -> tf.keras.Model:
    """Lazily load and cache the trained model.

    Returns:
        The loaded Keras model.

    Raises:
        FileNotFoundError: If no trained model exists at ``config.MODEL_PATH``.
    """
    global _model
    if _model is None:
        if not config.MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No trained model found at {config.MODEL_PATH}. Run train.py first."
            )
        logger.info("Loading model from %s", config.MODEL_PATH)
        _model = tf.keras.models.load_model(config.MODEL_PATH)
    return _model


def _get_class_names() -> list[str]:
    """Lazily load and cache the ordered class name list.

    Returns:
        Ordered list of class names (index = label id).
    """
    global _class_names
    if _class_names is None:
        _class_names = utils.load_class_names()
    return _class_names


def _load_and_prepare_image(image_path: Path) -> tf.Tensor:
    """Load a single image from disk and prepare it for model inference.

    Args:
        image_path: Path to a PNG image file.

    Returns:
        A ``float32`` tensor of shape ``(1, *config.IMAGE_SIZE, 3)`` ready
        to be passed to ``model.predict``.

    Raises:
        FileNotFoundError: If the image file does not exist.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    raw = tf.io.read_file(str(image_path))
    image = tf.io.decode_png(raw, channels=config.IMAGE_CHANNELS)
    image = tf.image.resize(image, config.IMAGE_SIZE, method="bilinear")
    image = preprocess_input(image)
    image = tf.expand_dims(image, axis=0)
    return image


def predict(image_path: str | Path) -> dict:
    """Run inference on a single wafer image and return a structured result.

    Args:
        image_path: Path to the PNG image to classify.

    Returns:
        Dictionary with the following keys::

            {
                "predicted_class": str,
                "confidence": float,
                "processing_time_ms": float,
                "top3_predictions": [{"class_name": str, "confidence": float}, ...],
                "probabilities": {class_name: float, ...},
            }

        ``probabilities`` follows the ordering defined in ``class_names.json``.

    Raises:
        FileNotFoundError: If the image or the trained model cannot be found.
    """
    image_path = Path(image_path)

    with utils.Timer() as timer:
        model = _get_model()
        class_names = _get_class_names()

        image_tensor = _load_and_prepare_image(image_path)
        probs = model.predict(image_tensor, verbose=0)[0]

        predicted_idx = int(np.argmax(probs))
        predicted_class = class_names[predicted_idx]
        confidence = float(probs[predicted_idx])

        top_k = config.TOP_K
        top_k_indices = np.argsort(probs)[-top_k:][::-1]
        top3_predictions = [
            {"class_name": class_names[i], "confidence": float(probs[i])}
            for i in top_k_indices
        ]

        probabilities = {
            class_names[i]: float(probs[i]) for i in range(len(class_names))
        }

    result = {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "processing_time_ms": round(timer.elapsed_ms, 3),
        "top3_predictions": top3_predictions,
        "probabilities": probabilities,
    }

    logger.info(
        "Predicted '%s' (confidence=%.4f) for %s in %.2fms",
        predicted_class,
        confidence,
        image_path.name,
        result["processing_time_ms"],
    )

    return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python predict.py <path_to_image.png>")
        sys.exit(1)

    output = predict(sys.argv[1])
    import json

    print(json.dumps(output, indent=2))