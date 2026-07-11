"""Central configuration for the WaferVision AI model pipeline.

This module is the SINGLE source of truth for every configurable value used
across preprocessing, training, evaluation, and prediction. No other module
should define its own magic numbers, paths, or hyperparameters; import them
from here instead.

All paths are resolved relative to the project root (the directory containing
this file) using ``pathlib`` so the pipeline works identically on Windows and
Linux.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Project root & directory layout
# ---------------------------------------------------------------------------

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent

# Dataset directories (read-only; never created, modified, or written to by
# this pipeline).
DATASET_DIR: Final[Path] = PROJECT_ROOT / "dataset"
TRAIN_DIR: Final[Path] = DATASET_DIR / "train"
VALIDATION_DIR: Final[Path] = DATASET_DIR / "validation"
TEST_DIR: Final[Path] = DATASET_DIR / "test"

# Output directories (created automatically if missing; see utils.py).
OUTPUT_DIR: Final[Path] = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR: Final[Path] = PROJECT_ROOT / "checkpoints"
LOG_DIR: Final[Path] = PROJECT_ROOT / "logs"
TENSORBOARD_DIR: Final[Path] = LOG_DIR / "tensorboard"
BACKUP_DIR: Final[Path] = PROJECT_ROOT / "backup"

# Specific output artifact paths.
MODEL_PATH: Final[Path] = OUTPUT_DIR / "wafer_model.keras"
BEST_CHECKPOINT_PATH: Final[Path] = CHECKPOINT_DIR / "best_model.keras"
CLASS_NAMES_PATH: Final[Path] = OUTPUT_DIR / "class_names.json"
ACCURACY_PLOT_PATH: Final[Path] = OUTPUT_DIR / "accuracy.png"
LOSS_PLOT_PATH: Final[Path] = OUTPUT_DIR / "loss.png"
CONFUSION_MATRIX_PATH: Final[Path] = OUTPUT_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH: Final[Path] = OUTPUT_DIR / "classification_report.txt"
TRAINING_HISTORY_CSV_PATH: Final[Path] = OUTPUT_DIR / "training_history.csv"
SAMPLE_PREDICTIONS_DIR: Final[Path] = OUTPUT_DIR / "sample_predictions"
TRAINING_LOG_PATH: Final[Path] = LOG_DIR / "training.log"
CSV_LOGGER_PATH: Final[Path] = LOG_DIR / "training_log.csv"

# ---------------------------------------------------------------------------
# Image / data pipeline configuration
# ---------------------------------------------------------------------------

# Native dataset image size is 512x512; EfficientNetB0's canonical input
# resolution is 224x224. Images are resized dynamically during loading only
# -- the source dataset files themselves are never modified.
ORIGINAL_IMAGE_SIZE: Final[tuple[int, int]] = (512, 512)
IMAGE_SIZE: Final[tuple[int, int]] = (224, 224)
IMAGE_CHANNELS: Final[int] = 3

BATCH_SIZE: Final[int] = 32
SHUFFLE_BUFFER_SIZE: Final[int] = 1000
USE_CACHE: Final[bool] = True
NUM_PARALLEL_CALLS: Final[int] = os.cpu_count() or 4
PREFETCH_BUFFER_SIZE: Final[int] = -1  # tf.data.AUTOTUNE, applied in preprocess.py

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

RANDOM_SEED: Final[int] = 42

# ---------------------------------------------------------------------------
# Model architecture configuration
# ---------------------------------------------------------------------------

BACKBONE: Final[str] = "EfficientNetB0"
BACKBONE_WEIGHTS: Final[str] = "imagenet"
DROPOUT_RATE: Final[float] = 0.3
DENSE_UNITS: Final[int] = 256
LABEL_SMOOTHING: Final[float] = 0.1

# Fraction of the backbone (from the top) to unfreeze during fine-tuning.
FINE_TUNE_UNFREEZE_FRACTION: Final[float] = 0.25  # 25% (within the 20-30% range)

# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

# Phase 1: train classifier head with frozen backbone.
INITIAL_EPOCHS: Final[int] = 20
INITIAL_LEARNING_RATE: Final[float] = 1e-3

# Phase 2: fine-tune with top backbone layers unfrozen.
FINE_TUNE_EPOCHS: Final[int] = 30
FINE_TUNE_LEARNING_RATE: Final[float] = 1e-5

WEIGHT_DECAY: Final[float] = 1e-4  # used by AdamW when available
USE_CLASS_WEIGHTS: Final[bool] = True

# ---------------------------------------------------------------------------
# Hardware / performance configuration
# ---------------------------------------------------------------------------

ENABLE_GPU_MEMORY_GROWTH: Final[bool] = True
USE_MIXED_PRECISION: Final[bool] = True
USE_XLA: Final[bool] = True

# ---------------------------------------------------------------------------
# Callback configuration
# ---------------------------------------------------------------------------

EARLY_STOPPING_PATIENCE: Final[int] = 8
EARLY_STOPPING_MONITOR: Final[str] = "val_loss"
REDUCE_LR_FACTOR: Final[float] = 0.5
REDUCE_LR_PATIENCE: Final[int] = 4
REDUCE_LR_MIN_LR: Final[float] = 1e-7

# ---------------------------------------------------------------------------
# Evaluation / prediction configuration
# ---------------------------------------------------------------------------

TOP_K: Final[int] = 3
NUM_SAMPLE_PREDICTIONS: Final[int] = 16

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

LOG_LEVEL: Final[str] = "INFO"
LOG_FORMAT: Final[str] = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"