"""Training entry point for the WaferVision AI model.

Orchestrates the full training run:
1. Environment setup (seeding, hardware config, logging).
2. Dataset loading via ``preprocess.py``.
3. Model construction via ``model.py``.
4. Phase 1: train the classifier head with a frozen backbone.
5. Phase 2: fine-tune with the top of the backbone unfrozen at a lower LR.
6. Persist the final model and training history.

Run with: ``python train.py``
"""

from __future__ import annotations

import csv
from pathlib import Path

import tensorflow as tf

import config
import model as model_lib
import preprocess
import utils

logger = utils.get_logger(__name__)


def build_callbacks(phase_name: str) -> list[tf.keras.callbacks.Callback]:
    """Build the standard callback set for a training phase.

    Args:
        phase_name: Short identifier for this phase (e.g. ``"initial"`` or
            ``"fine_tune"``), used to namespace checkpoint/log files so the
            two phases never overwrite each other's artifacts.

    Returns:
        List of configured Keras callbacks.
    """
    utils.ensure_output_dirs()

    checkpoint_path = config.CHECKPOINT_DIR / f"best_model_{phase_name}.keras"
    csv_log_path = config.LOG_DIR / f"training_log_{phase_name}.csv"
    tensorboard_path = config.TENSORBOARD_DIR / phase_name
    backup_path = config.BACKUP_DIR / phase_name

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=config.EARLY_STOPPING_MONITOR,
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=config.EARLY_STOPPING_MONITOR,
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=config.EARLY_STOPPING_MONITOR,
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.REDUCE_LR_MIN_LR,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(csv_log_path), append=False),
        tf.keras.callbacks.TensorBoard(log_dir=str(tensorboard_path)),
        tf.keras.callbacks.BackupAndRestore(backup_dir=str(backup_path)),
        tf.keras.callbacks.TerminateOnNaN(),
    ]

    return callbacks


def _merge_histories(
    history_initial: tf.keras.callbacks.History,
    history_fine_tune: tf.keras.callbacks.History,
) -> dict[str, list[float]]:
    """Concatenate the per-epoch metric histories of both training phases.

    Args:
        history_initial: History object from the frozen-backbone phase.
        history_fine_tune: History object from the fine-tuning phase.

    Returns:
        Dict mapping metric name to the full concatenated list of per-epoch
        values across both phases.
    """
    merged: dict[str, list[float]] = {}
    for key in history_initial.history:
        merged[key] = list(history_initial.history[key]) + list(
            history_fine_tune.history.get(key, [])
        )
    return merged


def save_training_history(history: dict[str, list[float]], path: Path = config.TRAINING_HISTORY_CSV_PATH) -> None:
    """Save the merged training history to a CSV file.

    Args:
        history: Dict mapping metric name to per-epoch values.
        path: Destination CSV file path.
    """
    utils.ensure_dir(path.parent)

    if not history:
        logger.warning("No training history to save.")
        return

    num_epochs = len(next(iter(history.values())))
    fieldnames = ["epoch"] + list(history.keys())

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(num_epochs):
            row = {"epoch": epoch + 1}
            for key, values in history.items():
                row[key] = values[epoch] if epoch < len(values) else ""
            writer.writerow(row)

    logger.info("Training history saved to %s", path)


def train() -> tf.keras.Model:
    """Run the full two-phase training pipeline and persist all outputs.

    Returns:
        The final trained Keras model.
    """
    utils.set_global_seed()
    utils.ensure_output_dirs()
    utils.log_environment_info(logger)
    utils.configure_hardware(logger)

    logger.info("=== Loading datasets ===")
    train_ds, val_ds, _test_ds, class_names = preprocess.load_datasets()
    num_classes = len(class_names)
    utils.save_class_names(class_names)

    class_weights = None
    if config.USE_CLASS_WEIGHTS:
        class_weights = preprocess.get_class_weights(class_names)
        logger.info("Using class weights: %s", class_weights)

    logger.info("=== Building model ===")
    net = model_lib.build_model(num_classes)
    net = model_lib.compile_model(net, learning_rate=config.INITIAL_LEARNING_RATE)
    net.summary(print_fn=logger.info)

    # -----------------------------------------------------------------
    # Phase 1: train classifier head, backbone frozen.
    # -----------------------------------------------------------------
    logger.info("=== Phase 1: training classifier head (frozen backbone) ===")
    history_initial = net.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.INITIAL_EPOCHS,
        callbacks=build_callbacks("initial"),
        class_weight=class_weights,
        verbose=1,
    )

    # -----------------------------------------------------------------
    # Phase 2: unfreeze top of backbone, fine-tune at a lower LR.
    # -----------------------------------------------------------------
    logger.info("=== Phase 2: fine-tuning (unfreezing top of backbone) ===")
    net = model_lib.unfreeze_top_layers(net, config.FINE_TUNE_UNFREEZE_FRACTION)
    net = model_lib.compile_model(net, learning_rate=config.FINE_TUNE_LEARNING_RATE)
    net.summary(print_fn=logger.info)

    history_fine_tune = net.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.FINE_TUNE_EPOCHS,
        callbacks=build_callbacks("fine_tune"),
        class_weight=class_weights,
        verbose=1,
    )

    # -----------------------------------------------------------------
    # Persist outputs.
    # -----------------------------------------------------------------
    merged_history = _merge_histories(history_initial, history_fine_tune)
    save_training_history(merged_history)

    utils.ensure_dir(config.MODEL_PATH.parent)
    net.save(config.MODEL_PATH)
    logger.info("Final model saved to %s", config.MODEL_PATH)

    return net


if __name__ == "__main__":
    train()