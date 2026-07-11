"""Shared reusable helper functions for the WaferVision AI model pipeline.

Any functionality needed by more than one module (logging setup, GPU
configuration, seeding, directory management, class-name I/O, timing) lives
here to avoid duplicate code and circular imports. This module imports only
from ``config`` and third-party libraries -- it never imports from
preprocess.py, model.py, train.py, evaluate.py, or predict.py.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

import config

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def get_logger(name: str) -> logging.Logger:
    """Create (or retrieve) a configured logger that writes to console and file.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.

    Returns:
        A configured ``logging.Logger`` instance. Safe to call multiple
        times; handlers are only attached once per logger name.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
    formatter = logging.Formatter(config.LOG_FORMAT)

    ensure_dir(config.LOG_DIR)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(config.TRAINING_LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def log_environment_info(logger: logging.Logger) -> None:
    """Log TensorFlow/Python versions and GPU availability.

    Args:
        logger: Logger instance to write environment details to.
    """
    logger.info("Python version: %s", platform.python_version())
    logger.info("TensorFlow version: %s", tf.__version__)
    logger.info("Platform: %s", platform.platform())

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            logger.info("GPU detected: %s", gpu.name)
    else:
        logger.warning("No GPU detected. Running on CPU.")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_global_seed(seed: int = config.RANDOM_SEED) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducible runs.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Hardware configuration
# ---------------------------------------------------------------------------


def configure_gpu(logger: logging.Logger) -> None:
    """Enable GPU memory growth to prevent TensorFlow from pre-allocating all VRAM.

    Args:
        logger: Logger instance for reporting configuration outcomes.
    """
    if not config.ENABLE_GPU_MEMORY_GROWTH:
        return

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            logger.info("Enabled memory growth for GPU: %s", gpu.name)
        except RuntimeError as exc:
            logger.warning("Could not set memory growth for %s: %s", gpu.name, exc)


def configure_mixed_precision(logger: logging.Logger) -> None:
    """Enable mixed-precision training (float16 compute, float32 variables) if supported.

    Args:
        logger: Logger instance for reporting configuration outcomes.
    """
    if not config.USE_MIXED_PRECISION:
        return

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        logger.warning("Mixed precision requested but no GPU is available; skipping.")
        return

    try:
        from tensorflow.keras import mixed_precision

        mixed_precision.set_global_policy("mixed_float16")
        logger.info("Mixed precision enabled (mixed_float16).")
    except Exception as exc:  # noqa: BLE001 - defensive: never crash training on this
        logger.warning("Could not enable mixed precision: %s", exc)


def configure_xla(logger: logging.Logger) -> None:
    """Enable XLA JIT compilation if configured and stable on this system.

    Args:
        logger: Logger instance for reporting configuration outcomes.
    """
    if not config.USE_XLA:
        return

    try:
        tf.config.optimizer.set_jit(True)
        logger.info("XLA JIT compilation enabled.")
    except Exception as exc:  # noqa: BLE001 - defensive: never crash training on this
        logger.warning("Could not enable XLA: %s", exc)


def configure_hardware(logger: logging.Logger) -> None:
    """Apply all hardware-related configuration (GPU growth, mixed precision, XLA).

    Args:
        logger: Logger instance for reporting configuration outcomes.
    """
    configure_gpu(logger)
    configure_mixed_precision(logger)
    configure_xla(logger)


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def ensure_dir(path: Path) -> Path:
    """Create a directory (and parents) if it does not already exist.

    Args:
        path: Directory path to create.

    Returns:
        The same path, for convenient chaining.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_output_dirs() -> None:
    """Create every output directory declared in config.py, if missing."""
    for directory in (
        config.OUTPUT_DIR,
        config.CHECKPOINT_DIR,
        config.LOG_DIR,
        config.TENSORBOARD_DIR,
        config.BACKUP_DIR,
        config.SAMPLE_PREDICTIONS_DIR,
    ):
        ensure_dir(directory)


# ---------------------------------------------------------------------------
# Class names
# ---------------------------------------------------------------------------


def discover_class_names(dataset_split_dir: Path) -> list[str]:
    """Auto-detect class names from subfolder names of a dataset split.

    Args:
        dataset_split_dir: Path to a dataset split directory (e.g. ``dataset/train``)
            whose immediate subdirectories are named after the classes.

    Returns:
        Sorted list of class names.

    Raises:
        FileNotFoundError: If the directory does not exist.
        ValueError: If no class subdirectories are found.
    """
    if not dataset_split_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_split_dir}")

    class_names = sorted(
        entry.name for entry in dataset_split_dir.iterdir() if entry.is_dir()
    )

    if not class_names:
        raise ValueError(f"No class subdirectories found in: {dataset_split_dir}")

    return class_names


def save_class_names(class_names: list[str], path: Path = config.CLASS_NAMES_PATH) -> None:
    """Persist the ordered class name list to a JSON file.

    Args:
        class_names: Ordered list of class names (index = label id).
        path: Destination JSON file path.
    """
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)


def load_class_names(path: Path = config.CLASS_NAMES_PATH) -> list[str]:
    """Load the ordered class name list from a JSON file.

    Args:
        path: Source JSON file path.

    Returns:
        Ordered list of class names (index = label id).

    Raises:
        FileNotFoundError: If the class names file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"class_names.json not found at {path}. Run training/evaluation first."
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


class Timer:
    """Simple context manager for measuring elapsed wall-clock time in milliseconds."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self.elapsed_ms: float = 0.0
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def count_images(directory: Path, extensions: tuple[str, ...] = (".png",)) -> int:
    """Count image files (recursively) under a directory matching given extensions.

    Args:
        directory: Root directory to search.
        extensions: File extensions to count (case-insensitive).

    Returns:
        Total number of matching image files.
    """
    if not directory.exists():
        return 0
    exts = {e.lower() for e in extensions}
    return sum(
        1
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    )