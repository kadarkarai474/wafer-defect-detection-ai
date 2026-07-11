"""Data loading and preprocessing pipeline for the WaferVision AI model.

Builds ``tf.data.Dataset`` pipelines for the train, validation, and test
splits: image loading, dynamic resizing to the model's expected input size,
EfficientNet-specific preprocessing, optional augmentation, and performant
batching (cache -> shuffle -> batch -> prefetch).

The dataset on disk is treated as strictly read-only: this module only ever
reads image bytes. It never renames, moves, deletes, or writes into
``dataset/``.
"""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

import config
import utils

logger = utils.get_logger(__name__)

AUTOTUNE = tf.data.AUTOTUNE


def _load_and_decode_image(file_path: tf.Tensor) -> tf.Tensor:
    """Read a PNG file from disk and decode it into an RGB uint8 tensor.

    Args:
        file_path: Scalar string tensor with the absolute path to a PNG image.

    Returns:
        A ``uint8`` tensor of shape ``(H, W, 3)``.
    """
    raw = tf.io.read_file(file_path)
    image = tf.io.decode_png(raw, channels=config.IMAGE_CHANNELS)
    return image


def _resize_and_preprocess(image: tf.Tensor) -> tf.Tensor:
    """Resize an image to the model input size and apply EfficientNet preprocessing.

    Args:
        image: ``uint8`` or ``float32`` tensor of shape ``(H, W, 3)``.

    Returns:
        ``float32`` tensor of shape ``(*config.IMAGE_SIZE, 3)``, scaled the
        way ``EfficientNetB0`` expects (via ``preprocess_input``).
    """
    image = tf.image.resize(image, config.IMAGE_SIZE, method="bilinear")
    image = preprocess_input(image)
    return image


def _augment(image: tf.Tensor) -> tf.Tensor:
    """Apply light, wafer-safe random augmentation to a training image.

    Augmentations are intentionally conservative: wafer defect patterns can
    be orientation- and contrast-sensitive, so only flips, small rotations
    (via 90-degree steps), and mild brightness/contrast jitter are applied.

    Args:
        image: ``float32`` preprocessed image tensor.

    Returns:
        Augmented ``float32`` image tensor of the same shape.
    """
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    return image


def _make_label_lookup(class_names: list[str]) -> tf.lookup.StaticHashTable:
    """Build a string-label -> integer-index lookup table.

    Args:
        class_names: Ordered list of class names (index = label id).

    Returns:
        A TensorFlow static hash table mapping class name to integer index.
    """
    keys = tf.constant(class_names)
    values = tf.constant(list(range(len(class_names))), dtype=tf.int64)
    initializer = tf.lookup.KeyValueTensorInitializer(keys, values)
    return tf.lookup.StaticHashTable(initializer, default_value=-1)


def _list_image_paths_and_labels(split_dir: Path, class_names: list[str]) -> tuple[list[str], list[str]]:
    """Enumerate all image file paths and their string class labels for a split.

    Args:
        split_dir: Directory containing one subfolder per class.
        class_names: Ordered list of class names to include (and validate against).

    Returns:
        Tuple of ``(file_paths, labels)`` as parallel Python lists.
    """
    file_paths: list[str] = []
    labels: list[str] = []

    for class_name in class_names:
        class_dir = split_dir / class_name
        if not class_dir.exists():
            logger.warning("Class folder missing in %s: %s", split_dir, class_name)
            continue
        for image_path in sorted(class_dir.glob("*.png")):
            file_paths.append(str(image_path))
            labels.append(class_name)

    return file_paths, labels


def build_dataset(
    split_dir: Path,
    class_names: list[str],
    *,
    training: bool,
    batch_size: int = config.BATCH_SIZE,
) -> tf.data.Dataset:
    """Build a performant ``tf.data.Dataset`` for one dataset split.

    Pipeline order: list files -> load/decode -> resize + EfficientNet
    preprocess -> (augment if training) -> one-hot encode label -> cache ->
    shuffle (training only) -> batch -> prefetch.

    Args:
        split_dir: Directory for the split (e.g. ``config.TRAIN_DIR``).
        class_names: Ordered list of class names (index = label id), shared
            across all splits so label indices are consistent.
        training: Whether this is the training split. Controls shuffling and
            augmentation.
        batch_size: Number of samples per batch.

    Returns:
        A batched, prefetched ``tf.data.Dataset`` yielding
        ``(image, one_hot_label)`` pairs.

    Raises:
        ValueError: If no images are found in ``split_dir``.
    """
    file_paths, str_labels = _list_image_paths_and_labels(split_dir, class_names)

    if not file_paths:
        raise ValueError(f"No images found under {split_dir}")

    num_classes = len(class_names)
    label_table = _make_label_lookup(class_names)

    path_ds = tf.data.Dataset.from_tensor_slices(file_paths)
    label_ds = tf.data.Dataset.from_tensor_slices(str_labels)
    label_ds = label_ds.map(
        lambda label: tf.one_hot(label_table.lookup(label), depth=num_classes),
        num_parallel_calls=AUTOTUNE,
    )

    image_ds = path_ds.map(_load_and_decode_image, num_parallel_calls=AUTOTUNE)
    image_ds = image_ds.map(_resize_and_preprocess, num_parallel_calls=AUTOTUNE)

    if training:
        image_ds = image_ds.map(_augment, num_parallel_calls=AUTOTUNE)

    dataset = tf.data.Dataset.zip((image_ds, label_ds))

    if config.USE_CACHE:
        dataset = dataset.cache()

    if training:
        dataset = dataset.shuffle(
            buffer_size=config.SHUFFLE_BUFFER_SIZE, seed=config.RANDOM_SEED
        )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(AUTOTUNE)

    logger.info(
        "Built %s dataset: %d images, %d classes, batch_size=%d",
        split_dir.name,
        len(file_paths),
        num_classes,
        batch_size,
    )

    return dataset


def get_class_weights(class_names: list[str]) -> dict[int, float]:
    """Compute inverse-frequency class weights from the training split.

    Args:
        class_names: Ordered list of class names (index = label id).

    Returns:
        Mapping of integer label index to class weight, suitable for passing
        as ``class_weight`` to ``model.fit``.
    """
    counts: dict[str, int] = {}
    for class_name in class_names:
        class_dir = config.TRAIN_DIR / class_name
        counts[class_name] = utils.count_images(class_dir)

    total = sum(counts.values())
    num_classes = len(class_names)

    class_weights: dict[int, float] = {}
    for idx, class_name in enumerate(class_names):
        count = counts[class_name]
        if count == 0:
            logger.warning("Class '%s' has zero training images.", class_name)
            class_weights[idx] = 1.0
            continue
        class_weights[idx] = total / (num_classes * count)

    return class_weights


def load_datasets() -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Discover classes and build train/validation/test datasets.

    Class names are discovered once from ``config.TRAIN_DIR`` and reused for
    the validation and test splits so label indices stay consistent across
    all three.

    Returns:
        Tuple of ``(train_ds, val_ds, test_ds, class_names)``.
    """
    class_names = utils.discover_class_names(config.TRAIN_DIR)
    logger.info("Discovered %d classes: %s", len(class_names), class_names)

    train_ds = build_dataset(config.TRAIN_DIR, class_names, training=True)
    val_ds = build_dataset(config.VALIDATION_DIR, class_names, training=False)
    test_ds = build_dataset(config.TEST_DIR, class_names, training=False)

    return train_ds, val_ds, test_ds, class_names