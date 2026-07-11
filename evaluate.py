"""Evaluation entry point for the WaferVision AI model.

Loads the trained model and evaluates it EXCLUSIVELY on the held-out test
split. Produces all metrics, plots, and reports required by the project
spec and writes them to the configured output directory.

Run with: ``python evaluate.py``
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering, safe for servers/CI
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

import config
import preprocess
import utils

logger = utils.get_logger(__name__)


def load_trained_model(model_path: Path = config.MODEL_PATH) -> tf.keras.Model:
    """Load the saved trained model from disk.

    Args:
        model_path: Path to the ``.keras`` model file.

    Returns:
        The loaded Keras model.

    Raises:
        FileNotFoundError: If no trained model exists at ``model_path``.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {model_path}. Run train.py first."
        )
    return tf.keras.models.load_model(model_path, compile=False)


def collect_predictions(
    model: tf.keras.Model, test_ds: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over the full test dataset and collect labels/predictions.

    Args:
        model: Trained Keras model.
        test_ds: Batched test ``tf.data.Dataset`` yielding ``(image, one_hot_label)``.

    Returns:
        Tuple of ``(y_true, y_pred, y_prob)`` where ``y_true``/``y_pred`` are
        integer class indices and ``y_prob`` holds the full softmax output.
    """
    y_true_batches = []
    y_prob_batches = []

    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_prob_batches.append(probs)
        y_true_batches.append(labels.numpy())

    y_prob = np.concatenate(y_prob_batches, axis=0)
    y_true_onehot = np.concatenate(y_true_batches, axis=0)

    y_true = np.argmax(y_true_onehot, axis=1)
    y_pred = np.argmax(y_prob, axis=1)

    return y_true, y_pred, y_prob


def compute_top_k_accuracy(y_true: np.ndarray, y_prob: np.ndarray, k: int = config.TOP_K) -> float:
    """Compute top-k accuracy from true labels and predicted probabilities.

    Args:
        y_true: Integer array of true class indices, shape ``(N,)``.
        y_prob: Float array of predicted class probabilities, shape ``(N, C)``.
        k: Number of top predictions to consider a hit.

    Returns:
        Top-k accuracy as a float in ``[0, 1]``.
    """
    top_k_preds = np.argsort(y_prob, axis=1)[:, -k:]
    hits = [y_true[i] in top_k_preds[i] for i in range(len(y_true))]
    return float(np.mean(hits))


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    path: Path = config.CLASSIFICATION_REPORT_PATH,
) -> str:
    """Generate and save the sklearn text classification report.

    Args:
        y_true: Integer array of true class indices.
        y_pred: Integer array of predicted class indices.
        class_names: Ordered list of class names.
        path: Destination text file path.

    Returns:
        The generated report as a string.
    """
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    utils.ensure_dir(path.parent)
    path.write_text(report, encoding="utf-8")
    logger.info("Classification report saved to %s", path)
    return report


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    path: Path = config.CONFUSION_MATRIX_PATH,
) -> None:
    """Compute the confusion matrix and save it as a PNG heatmap.

    Args:
        y_true: Integer array of true class indices.
        y_pred: Integer array of predicted class indices.
        class_names: Ordered list of class names.
        path: Destination PNG file path.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.6), max(6, len(class_names) * 0.6)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=True)
    ax.set_title("Confusion Matrix - Test Set")
    fig.tight_layout()

    utils.ensure_dir(path.parent)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix plot saved to %s", path)


def save_training_curves(
    history_csv_path: Path = config.TRAINING_HISTORY_CSV_PATH,
    accuracy_plot_path: Path = config.ACCURACY_PLOT_PATH,
    loss_plot_path: Path = config.LOSS_PLOT_PATH,
) -> None:
    """Plot and save accuracy/loss curves from the saved training history CSV.

    Args:
        history_csv_path: Path to the training history CSV produced by train.py.
        accuracy_plot_path: Destination PNG path for the accuracy curve.
        loss_plot_path: Destination PNG path for the loss curve.
    """
    if not history_csv_path.exists():
        logger.warning(
            "Training history not found at %s; skipping accuracy/loss plots. "
            "Run train.py first to generate it.",
            history_csv_path,
        )
        return

    epochs: list[int] = []
    rows: list[dict[str, str]] = []
    with history_csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            epochs.append(int(row["epoch"]))

    def _series(key: str) -> list[float]:
        return [float(row[key]) for row in rows if key in row and row[key] != ""]

    # Accuracy plot.
    if "accuracy" in rows[0] and "val_accuracy" in rows[0]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, _series("accuracy"), label="Train Accuracy")
        ax.plot(epochs, _series("val_accuracy"), label="Validation Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Training vs Validation Accuracy")
        ax.legend()
        fig.tight_layout()
        utils.ensure_dir(accuracy_plot_path.parent)
        fig.savefig(accuracy_plot_path, dpi=150)
        plt.close(fig)
        logger.info("Accuracy plot saved to %s", accuracy_plot_path)

    # Loss plot.
    if "loss" in rows[0] and "val_loss" in rows[0]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, _series("loss"), label="Train Loss")
        ax.plot(epochs, _series("val_loss"), label="Validation Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training vs Validation Loss")
        ax.legend()
        fig.tight_layout()
        utils.ensure_dir(loss_plot_path.parent)
        fig.savefig(loss_plot_path, dpi=150)
        plt.close(fig)
        logger.info("Loss plot saved to %s", loss_plot_path)


def save_sample_predictions(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: list[str],
    output_dir: Path = config.SAMPLE_PREDICTIONS_DIR,
    num_samples: int = config.NUM_SAMPLE_PREDICTIONS,
) -> None:
    """Save a grid image of sample test predictions with true/predicted labels.

    Args:
        model: Trained Keras model.
        test_ds: Batched test ``tf.data.Dataset``.
        class_names: Ordered list of class names.
        output_dir: Directory to save the sample predictions grid image into.
        num_samples: Number of sample images to include in the grid.
    """
    utils.ensure_dir(output_dir)

    images_collected: list[np.ndarray] = []
    true_labels: list[int] = []

    for images, labels in test_ds.unbatch().take(num_samples):
        images_collected.append(images.numpy())
        true_labels.append(int(np.argmax(labels.numpy())))

    if not images_collected:
        logger.warning("No test samples available for sample prediction grid.")
        return

    batch = np.stack(images_collected, axis=0)
    probs = model.predict(batch, verbose=0)
    pred_labels = np.argmax(probs, axis=1)

    # Undo EfficientNet preprocessing (roughly) for visualization purposes.
    display_images = batch - batch.min(axis=(1, 2, 3), keepdims=True)
    max_vals = display_images.max(axis=(1, 2, 3), keepdims=True)
    max_vals[max_vals == 0] = 1.0
    display_images = display_images / max_vals

    cols = 4
    rows_grid = int(np.ceil(len(images_collected) / cols))
    fig, axes = plt.subplots(rows_grid, cols, figsize=(cols * 3, rows_grid * 3))
    axes = np.array(axes).reshape(-1)

    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= len(images_collected):
            continue
        ax.imshow(display_images[i])
        true_name = class_names[true_labels[i]]
        pred_name = class_names[pred_labels[i]]
        color = "green" if true_labels[i] == pred_labels[i] else "red"
        ax.set_title(f"T: {true_name}\nP: {pred_name}", color=color, fontsize=9)

    fig.tight_layout()
    grid_path = output_dir / "sample_predictions_grid.png"
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)
    logger.info("Sample predictions grid saved to %s", grid_path)


def evaluate() -> dict[str, float]:
    """Run full evaluation on the test set and persist all artifacts.

    Returns:
        Dict of summary metrics (accuracy, precision, recall, f1, top-k accuracy).
    """
    utils.set_global_seed()
    utils.ensure_output_dirs()
    utils.log_environment_info(logger)

    class_names = utils.load_class_names()
    net = load_trained_model()

    logger.info("=== Loading test dataset ===")
    test_ds = preprocess.build_dataset(
        config.TEST_DIR, class_names, training=False
    )

    logger.info("=== Running inference on test set ===")
    y_true, y_pred, y_prob = collect_predictions(net, test_ds)

    accuracy = float(np.mean(y_true == y_pred))
    top_k_acc = compute_top_k_accuracy(y_true, y_prob, k=config.TOP_K)

    report_text = save_classification_report(y_true, y_pred, class_names)
    save_confusion_matrix_plot(y_true, y_pred, class_names)
    save_training_curves()
    save_sample_predictions(net, test_ds, class_names)

    from sklearn.metrics import f1_score, precision_score, recall_score

    precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    summary = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top_3_accuracy": top_k_acc,
    }

    logger.info("=== Test Set Evaluation Summary ===")
    for key, value in summary.items():
        logger.info("%s: %.4f", key, value)
    logger.info("Full classification report:\n%s", report_text)

    return summary


if __name__ == "__main__":
    evaluate()