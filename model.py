"""EfficientNetB0 transfer-learning model architecture for WaferVision AI.

This module is responsible ONLY for building and (un)freezing the model
architecture. Dataset loading lives in ``preprocess.py``; the training loop
lives in ``train.py``.
"""

from __future__ import annotations

import logging

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

import config
import utils

logger = utils.get_logger(__name__)


# Names of every layer added on top of the EfficientNetB0 backbone within
# ``build_model``. These are the classification "head" layers.
#
# Why this exists: ``build_model`` constructs EfficientNetB0 with
# ``input_tensor=inputs``. When a backbone is built this way, Keras shares
# the outer model's input tensor with the backbone's internal graph, which
# causes the backbone's layers to be flattened directly into the outer
# functional model's ``layers`` list -- the backbone no longer appears as a
# single nested ``tf.keras.Model`` entry. As a result, the backbone cannot be
# located by scanning ``model.layers`` for a nested ``tf.keras.Model``
# instance (that scan simply finds nothing and raises ``ValueError``).
#
# Instead, we exploit the fact that the head layers have fixed, known names
# assigned explicitly in ``build_model``. Any layer in ``model.layers`` whose
# name is NOT in this set is, by construction, part of the EfficientNetB0
# backbone -- regardless of how Keras chooses to flatten or nest the graph.
# This makes backbone retrieval robust to the flattening behavior described
# above.
_HEAD_LAYER_NAMES: frozenset[str] = frozenset(
    {
        "image_input",
        "global_average_pooling",
        "bn_head_1",
        "dropout_head_1",
        "dense_head",
        "bn_head_2",
        "dropout_head_2",
        "predictions",
    }
)


def build_model(num_classes: int) -> tf.keras.Model:
    """Construct the EfficientNetB0-based classifier with a frozen backbone.

    Architecture: EfficientNetB0 (ImageNet weights, no top) ->
    GlobalAveragePooling2D -> BatchNormalization -> Dropout -> Dense (ReLU) ->
    BatchNormalization -> Dropout -> Dense (Softmax).

    The backbone is frozen (``trainable = False``) by default; call
    ``unfreeze_top_layers`` before the fine-tuning phase.

    Args:
        num_classes: Number of output classes, auto-detected from the
            dataset -- never hardcoded.

    Returns:
        An uncompiled ``tf.keras.Model``.
    """
    inputs = layers.Input(shape=(*config.IMAGE_SIZE, config.IMAGE_CHANNELS), name="image_input")

    backbone = EfficientNetB0(
        include_top=False,
        weights=config.BACKBONE_WEIGHTS,
        input_tensor=inputs,
        pooling=None,
    )
    backbone.trainable = False

    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(backbone.output)
    x = layers.BatchNormalization(name="bn_head_1")(x)
    x = layers.Dropout(config.DROPOUT_RATE, name="dropout_head_1")(x)
    x = layers.Dense(config.DENSE_UNITS, activation="relu", name="dense_head")(x)
    x = layers.BatchNormalization(name="bn_head_2")(x)
    x = layers.Dropout(config.DROPOUT_RATE, name="dropout_head_2")(x)

    # Softmax output kept in float32 even under mixed precision for numerical
    # stability of the loss computation.
    outputs = layers.Dense(
        num_classes, activation="softmax", dtype="float32", name="predictions"
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="WaferVision_EfficientNetB0")

    logger.info(
        "Built model '%s' with %d output classes (backbone frozen).",
        model.name,
        num_classes,
    )

    return model


def _get_backbone_layers(model: tf.keras.Model) -> list[tf.keras.layers.Layer]:
    """Reliably retrieve the EfficientNetB0 backbone's constituent layers.

    Because ``build_model`` constructs EfficientNetB0 with
    ``input_tensor=inputs``, Keras flattens the backbone's internal layers
    directly into the outer functional model's ``layers`` list rather than
    nesting them as a single sub-model entry. Scanning ``model.layers`` for a
    nested ``tf.keras.Model`` instance therefore fails to find the backbone.

    This function instead identifies backbone layers by exclusion: every
    layer added on top of the backbone in ``build_model`` has a fixed, known
    name (see ``_HEAD_LAYER_NAMES``). Any layer in ``model.layers`` that is
    not one of those head layers is, by construction, part of the
    EfficientNetB0 backbone. This works regardless of whether Keras flattens
    or nests the backbone's graph, and does not depend on custom Python
    attributes surviving model construction.

    Args:
        model: Model previously built by ``build_model``.

    Returns:
        List of backbone layer instances, in graph order.

    Raises:
        ValueError: If no backbone layers can be identified (e.g. the model
            was not built by ``build_model``).
    """
    backbone_layers = [
        layer for layer in model.layers if layer.name not in _HEAD_LAYER_NAMES
    ]

    if not backbone_layers:
        raise ValueError("Could not locate EfficientNetB0 backbone within the model.")

    return backbone_layers


def unfreeze_top_layers(
    model: tf.keras.Model,
    unfreeze_fraction: float = config.FINE_TUNE_UNFREEZE_FRACTION,
) -> tf.keras.Model:
    """Unfreeze the top N% of the EfficientNetB0 backbone for fine-tuning.

    BatchNormalization layers within the unfrozen range are kept frozen
    (``trainable = False``) even when unfrozen positionally, which is the
    recommended EfficientNet fine-tuning practice -- it prevents BN running
    statistics from being destabilized by a small fine-tuning batch size.

    Args:
        model: Model previously built by ``build_model``.
        unfreeze_fraction: Fraction (0.0-1.0) of backbone layers, counted
            from the top, to make trainable.

    Returns:
        The same model instance, mutated in place, with the backbone
        partially unfrozen.

    Raises:
        ValueError: If the EfficientNetB0 backbone layers cannot be located.
    """
    backbone_layers = _get_backbone_layers(model)

    # Mirror the previous "backbone.trainable = True" step: mark every
    # backbone layer trainable first, then re-freeze the bottom portion and
    # all BatchNormalization layers below.
    for layer in backbone_layers:
        layer.trainable = True

    num_layers = len(backbone_layers)
    num_to_unfreeze = max(1, int(num_layers * unfreeze_fraction))
    freeze_boundary = num_layers - num_to_unfreeze

    frozen_count = 0
    trainable_count = 0
    for i, layer in enumerate(backbone_layers):
        if i < freeze_boundary or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
            frozen_count += 1
        else:
            layer.trainable = True
            trainable_count += 1

    logger.info(
        "Fine-tuning: unfroze top %.0f%% of backbone (%d trainable layers, "
        "%d frozen, BatchNorm layers kept frozen).",
        unfreeze_fraction * 100,
        trainable_count,
        frozen_count,
    )

    return model


def get_optimizer(learning_rate: float) -> tf.keras.optimizers.Optimizer:
    """Build the training optimizer, preferring AdamW with a fallback to Adam.

    Args:
        learning_rate: Learning rate for the optimizer.

    Returns:
        An AdamW optimizer if available in this TensorFlow/Keras build,
        otherwise a plain Adam optimizer.
    """
    try:
        return tf.keras.optimizers.AdamW(
            learning_rate=learning_rate, weight_decay=config.WEIGHT_DECAY
        )
    except AttributeError:
        logger.warning("AdamW not available in this TensorFlow build; falling back to Adam.")
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)


def compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    """Compile the model with loss, optimizer, and metrics per the project spec.

    Args:
        model: The model to compile.
        learning_rate: Learning rate to use for this training phase.

    Returns:
        The same model instance, compiled in place.
    """
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=config.LABEL_SMOOTHING)

    metrics = [
        tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.TopKCategoricalAccuracy(k=config.TOP_K, name="top_3_accuracy"),
    ]

    model.compile(
        optimizer=get_optimizer(learning_rate),
        loss=loss,
        metrics=metrics,
    )

    return model