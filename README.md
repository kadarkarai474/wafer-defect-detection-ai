# WaferVision AI

## Automated Wafer Defect Classification Using EfficientNetB0 Transfer Learning

## Overview

WaferVision AI is a deep learning project for automatic semiconductor wafer defect classification. The system uses transfer learning with EfficientNetB0 to classify wafer map images into multiple defect categories with high accuracy.

The project includes:

* Dataset preprocessing
* EfficientNetB0 transfer learning
* Two-phase training
* Fine-tuning
* Model checkpointing
* GPU acceleration (TensorFlow + CUDA)
* Single-image prediction
* Training history logging
* TensorBoard support

---

# Features

* EfficientNetB0 pretrained on ImageNet
* Frozen backbone training
* Fine-tuning with partial backbone unfreezing
* Automatic checkpoint saving
* Early stopping
* ReduceLROnPlateau
* TensorBoard logging
* CSV training history
* Single-image inference
* Top-3 predictions
* Confidence scores
* Automatic class loading

---

# Dataset

The project classifies wafer images into the following defect classes:

* Center
* Donut
* Edge-Local
* Edge-Ring
* Local
* Near-Full
* None
* Random
* Scratch

The dataset is automatically loaded using `preprocess.py`.

---

# Model Architecture

Input Image

↓

EfficientNetB0 (ImageNet Weights)

↓

GlobalAveragePooling2D

↓

BatchNormalization

↓

Dropout

↓

Dense (ReLU)

↓

BatchNormalization

↓

Dropout

↓

Softmax Output Layer

---

# Training Strategy

## Phase 1

* Backbone Frozen
* Train only classification head
* Initial learning rate

## Phase 2

* Unfreeze the top EfficientNet layers
* Keep BatchNormalization layers frozen
* Fine-tune with a lower learning rate

---

# Project Structure

```text
project_x/
│
├── train.py
├── predict.py
├── model.py
├── preprocess.py
├── config.py
├── utils.py
├── requirements.txt
├── README.md
│
├── outputs/
│   ├── wafer_model.keras
│   ├── training_history.csv
│
├── checkpoints/
│   ├── best_model_initial.keras
│   ├── best_model_fine_tune.keras
│
├── logs/
│
├── backup/
│
└── dataset/
```

---

# Installation

Clone the repository.

```bash
git clone <repository_url>
cd project_x
```

Create a virtual environment.

```bash
python -m venv venv
```

Activate the environment.

Windows

```bash
venv\Scripts\activate
```

Linux / WSL

```bash
source venv/bin/activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

# Training

Run:

```bash
python train.py
```

The training pipeline automatically performs:

* Dataset loading
* Model creation
* Phase 1 training
* Phase 2 fine-tuning
* Checkpoint saving
* Final model saving

The trained model is stored at:

```text
outputs/wafer_model.keras
```

---

# Prediction

Predict a single wafer image.

```bash
python predict.py path/to/image.png
```

Example:

```bash
python predict.py dataset/test/Edge-Ring/edge_ring_0070.png
```

Example output:

```json
{
  "predicted_class": "Edge-Ring",
  "confidence": 0.9859,
  "top3_predictions": [
    {
      "class_name": "Edge-Ring",
      "confidence": 0.9859
    },
    {
      "class_name": "Random",
      "confidence": 0.0040
    },
    {
      "class_name": "Center",
      "confidence": 0.0036
    }
  ]
}
```

---

# Output Files

## Final Model

```text
outputs/wafer_model.keras
```

## Best Checkpoints

```text
checkpoints/best_model_initial.keras

checkpoints/best_model_fine_tune.keras
```

## Training History

```text
outputs/training_history.csv
```

---

# Performance

Validation Accuracy

**92.30%**

Validation Precision

**94.11%**

Validation Recall

**90.00%**

Top-3 Validation Accuracy

**100.00%**

---

# Technologies Used

* Python
* TensorFlow 2.18
* Keras
* EfficientNetB0
* NumPy
* Pandas
* Matplotlib
* OpenCV
* Pillow
* Scikit-learn

---

# Hardware

GPU

* NVIDIA GeForce RTX 3050 Laptop GPU

Framework

* TensorFlow GPU

Operating System

* Ubuntu 24.04 (WSL)

---

# Future Improvements

* EfficientNetB3/B4
* Hyperparameter optimization
* Model quantization
* ONNX/TensorRT export
* Web deployment using Flask or FastAPI
* Real-time wafer defect detection
* Explainable AI using Grad-CAM

---

# License

This project is intended for academic and educational purposes.
