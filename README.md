# Neural Network-Based PPE Compliance Detection and Automated Access Control

**Author:** Edrees Ahmed
**University:** University of Detroit Mercy
**Course:** ELEE 5750 - Deep Learning
**Date:** December 2026

## Project Overview

This project implements a deep learning-based personal protective
equipment (PPE) compliance detection system integrated with an
Arduino-controlled turnstile prototype.

The system verifies five required PPE items:

- Helmet
- Safety glasses
- Safety vest
- Left glove
- Right glove

Access is granted only when all five items pass verification.

## System Architecture

USB Camera
-> YOLO11n Person Detection
-> YOLO11n Pose Estimation
-> Body Region Extraction
-> Four Custom CNN Classifiers
-> Confidence Thresholding
-> Five-Frame Temporal Verification
-> Arduino Turnstile Control

The pretrained YOLO models are used for localization only.
The four custom PPE classifiers were independently trained from scratch.

## Custom CNN Architecture

Version 2 uses a custom VGG-style CNN for binary classification.

- Input: RGB 224 x 224
- Four convolutional blocks
- Eight convolutional layers
- Kernel size: 3 x 3
- Convolution stride: 1
- Padding: 1
- Batch normalization
- ReLU activation
- 2 x 2 max pooling
- Global average pooling
- Dropout: 0.40 and 0.30
- Fully connected layers: 256 -> 128 -> 2
- Softmax confidence scores during inference
- 1,207,330 trainable parameters per CNN

The feature extractor produces the following dimensions:

    Input:   3 x 224 x 224
    Block 1: 32 x 112 x 112
    Block 2: 64 x 56 x 56
    Block 3: 128 x 28 x 28
    Block 4: 256 x 14 x 14

## Training Configuration

- Optimizer: AdamW
- Learning rate: 0.0003
- Weight decay: 0.0001
- Batch size: 32
- Epochs: 20
- Loss: Cross-entropy
- Scheduler: ReduceLROnPlateau
- Scheduler factor: 0.5
- Scheduler patience: 3
- Checkpoint: Highest validation accuracy

Training augmentation includes horizontal flipping,
rotation of up to 10 degrees, brightness and contrast
variation of 20%, and saturation variation of 10%.

## Dataset

The project uses the SH17 industrial safety dataset,
containing 8,099 original images and 17 annotated categories.

Dataset reference:

Ahmad and Rahimi, SH17: A dataset for human safety and
personal protective equipment detection in manufacturing industry.
Journal of Safety Science and Resilience, 2025.

https://doi.org/10.1016/j.jnlssr.2024.09.002

The original dataset is not included in this repository.

Each classification task uses balanced positive and negative
samples, grouped by original source image before splitting.

| PPE | Training | Validation | Testing |
|---|---:|---:|---:|
| Helmet | 1008 | 174 | 192 |
| Glasses | 2096 | 430 | 446 |
| Vest | 600 | 112 | 122 |
| Gloves | 3764 | 862 | 808 |
| Total | 7468 | 1578 | 1568 |

Total balanced samples: 10,614.

## Installation

The original implementation was developed on Ubuntu Linux
using Python 3.14.6, PyTorch, CUDA and an NVIDIA RTX 4090.

Clone the repository:

    git clone https://github.com/EdreesAhmed/ppe-compliance-detection.git
    cd ppe-compliance-detection

Create a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

Install a compatible NVIDIA driver and PyTorch CUDA build
when GPU acceleration is required.

The recorded dependencies reflect the original development
environment. Installation on other systems has not been
independently validated.

## Running the System

The four final trained CNN models are included.

Connect a USB webcam and run:

    ./run_ppe.sh --no-arduino

To run with Arduino hardware:

    ./run_ppe.sh

Linux camera devices are detected automatically when no
explicit camera device is configured.

Optional device configuration:

    export PPE_CAMERA=/dev/video0
    export PPE_ARDUINO=/dev/ttyUSB0

The required pretrained YOLO11n and YOLO11n-pose models
can be downloaded by Ultralytics when first loaded.

## Dataset Reconstruction

Download and extract the SH17 dataset so that the following
directories exist:

    data/raw/sh17/images/
    data/raw/sh17/labels/

From the repository root, generate the classification crops:

    python experiments/dataset/build_helmet_dataset.py
    python experiments/dataset/build_glasses_dataset.py
    python experiments/dataset/build_vest_dataset.py
    python experiments/dataset/build_glove_dataset.py

Restore the original dataset split membership:

    python experiments/dataset/restore_exact_splits.py

Verify reconstructed image checksums:

    sha256sum -c reproducibility/dataset_checksums.sha256

The original random splitting scripts are retained for reference.
They should not be rerun when reproducing the original results,
because directory ordering may affect split membership.

Exact split reconstruction is supported by the saved manifest,
but has not yet been validated on an independent installation.

## Training the CNNs

Run from the repository root:

    python experiments/training/train_helmet_cnn_v2.py
    python experiments/training/train_glasses_cnn_v2.py
    python experiments/training/train_vest_cnn_v2.py
    python experiments/training/train_glove_cnn_v2.py

Back up the supplied trained models before retraining,
because training scripts may overwrite existing checkpoints.

V1 baseline training scripts are also included.

Retraining may produce different numerical results because
complete deterministic training was not independently verified.

## Evaluating the CNNs

With the original dataset splits reconstructed, run:

    python experiments/evaluation/evaluate_helmet_cnn_v2.py
    python experiments/evaluation/evaluate_glasses_cnn_v2.py
    python experiments/evaluation/evaluate_vest_cnn_v2.py
    python experiments/evaluation/evaluate_glove_cnn_v2.py

The V1 evaluation scripts and archived weights are included
for baseline comparison.

Verify the supplied model weights:

    sha256sum -c reproducibility/model_checksums.sha256

## Experimental Results

| PPE | V1 Accuracy | V2 Accuracy | V2 Precision | V2 Recall | V2 F1 |
|---|---:|---:|---:|---:|---:|
| Helmet | 78.65% | 86.46% | 83.02% | 91.67% | 87.13% |
| Glasses | 60.31% | 86.55% | 90.95% | 81.17% | 85.78% |
| Vest | 73.77% | 91.80% | 98.11% | 85.25% | 91.23% |
| Gloves | 85.77% | 90.59% | 94.09% | 86.63% | 90.21% |

These are the metrics as reported in the original evaluations.

Mean classifier accuracy:

- V1: 74.63%
- V2: 88.85%

This is the unweighted mean of the four classifier accuracies,
not overall access-control accuracy.

## Confidence Thresholds

| PPE | FAIL <= | PASS >= |
|---|---:|---:|
| Helmet | 0.10 | 0.80 |
| Glasses | 0.10 | 0.75 |
| Vest | 0.10 | 0.90 |
| Glove | 0.03 | 0.90 |

Scores between the thresholds are classified as UNCERTAIN.

Five-frame verification:

- At least four PASS predictions: final PASS.
- At least two FAIL predictions: final FAIL.
- Otherwise: UNCERTAIN.

All five required PPE items must receive final PASS before
access is granted.

## Live Experimental Results

- Recorded frames: 100
- Individual PPE predictions: 500
- Correct predictions: 349
- False passes: 9
- False fails: 0
- Uncertain predictions: 142
- Single-frame classification success: 69.8%
- Multi-frame classification success: 70.0%
- Correct software access decisions: 20 out of 20
- Average sampled-frame processing latency: 25.68 ms

The sunglasses ground-truth label was corrected from PPE
present to PPE absent during presentation analysis.
Original experimental CSV records are preserved.

The experiment involved one participant under limited
environmental conditions. The 20 correct software decisions
do not establish general industrial reliability.

## Arduino Integration

Hardware:

- Arduino Uno-compatible board
- Continuous-rotation servo
- USB serial connection
- Four-arm miniature turnstile

Configuration:

- Serial baud rate: 9600
- Servo signal pin: D9
- Motion pulse: 1600 microseconds
- Rotation duration: 360 milliseconds
- Neutral pulse: 1500 microseconds
- Rearm after three seconds of clear camera view

Firmware location:

    hardware/gate_controller/gate_controller.ino

Upload using Arduino IDE or Arduino CLI with the Arduino AVR
core and Servo library installed.

Use an appropriately rated servo power supply and common ground.

The physical prototype uses open-loop timed rotation and
does not include angular position feedback.

## Repository Structure

- src/: Main implementation and CNN architecture
- models/: Trained model weights
- models/archive/: Baseline and exploratory models
- experiments/dataset/: Dataset preprocessing and reconstruction
- experiments/training/: CNN training scripts
- experiments/evaluation/: Evaluation scripts
- experiments/calibration/: Threshold selection scripts
- experiments/live_tests/: Live testing scripts
- hardware/: Arduino firmware
- outputs/metrics/: Original CNN experimental results
- results/live_testing/: Original live experimental CSV files
- reproducibility/: Dataset manifests and checksums
- technical_export/: Technical configuration records

## Limitations and Future Work

- Sensitivity to background and lighting conditions
- Domain shift between annotation-based and live pose-based crops
- Ordinary sunglasses may be mistaken for safety glasses
- Limited number of experimental participants
- No independent worker identity tracking
- Open-loop servo rotation
- No formal industrial safety certification

Future work includes hard-negative mining, larger and more
diverse training datasets, additional participant testing,
improved region extraction, and closed-loop motor control.

This system is an academic engineering prototype and must not
be relied upon as a certified industrial safety system.
