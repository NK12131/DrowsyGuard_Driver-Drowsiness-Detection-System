# DrowsyGuard: Real-Time Driver Drowsiness Detection System

> Dual-layer fatigue detection combining deep learning classification and live Eye Aspect Ratio tracking to flag drowsy drivers before accidents occur.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.92%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)]()

---

## Overview

Drowsy driving is a leading cause of road accidents worldwide. DrowsyGuard addresses this by combining two complementary detection strategies:

- **MobileNetV2 classifier** fine-tuned on 41K labeled driver images to predict drowsiness states with 99.92% test accuracy
- **Eye Aspect Ratio (EAR) module**  real-time eye landmark tracking via MediaPipe and OpenCV to detect eye closure patterns live

Together, they provide both predictive and immediate detection, reducing false alarms while improving response time.

---

## Results

| Metric | Training | Validation | Testing |
|--------|----------|------------|---------|
| Accuracy | 99.87% | 99.89% | **99.92%** |
| Loss | 0.0089 | 0.0089 | 0.0058 |

---

## Dataset

**Driver Drowsiness Dataset (DDD)**

- 41,790 RGB images at 227×227 pixels
- Binary classes: `Drowsy` / `Non-Drowsy`
- Split: 60% train · 20% validation · 20% test

---

## Architecture

### MobileNetV2 Classifier
- Pre-trained on ImageNet (transfer learning)
- Last 25 layers removed; replaced with custom binary classification head
- Trained on TPU infrastructure for stability and speed

### EAR Detection Module
- Facial landmark detection via MediaPipe
- **EAR threshold:** 0.57
- **Frame check window:** 18 frames
- **Consecutive frames to trigger alert:** 10 (minimizes false positives)

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Deep Learning | TensorFlow, MobileNetV2 |
| Computer Vision | OpenCV, MediaPipe |
| Training Infrastructure | TPU (Google Cloud) |
| Language | Python 3.8+ |

---

## Installation

```bash
git clone https://github.com/yourusername/drowsyguard.git
cd drowsyguard
pip install -r requirements.txt
```

---

## Usage

### Real-Time Detection (Webcam)
```bash
python real_time_detection.py
```

### Single Image Classification
```bash
python classify_image.py --image path/to/image.jpg
```

---

## Project Structure

```
drowsyguard/
├── data/                    # Train, validation, and test sets
├── models/                  # Saved model weights
├── src/
│   ├── preprocessing.py     # Data pipeline and augmentation
│   ├── model.py             # MobileNetV2 architecture
│   └── ear_detection.py     # EAR algorithm and landmark tracking
├── notebooks/               # EDA and training analysis
├── real_time_detection.py   # Live webcam inference
├── classify_image.py        # Single-image classification
└── requirements.txt
```

---

## Challenges & Solutions

**Computational Instability**
Google Colab sessions timed out during long training runs. Migrated to TPU infrastructure for consistent, uninterrupted training.

**TensorFlow + OpenCV Compatibility**
Encountered library conflicts between TensorFlow and cv2. Resolved by isolating real-time inference testing to webcam-captured images outside the training environment.

---

## References

- Dalve et al. (2023). *Real Time Prevention of Driver Fatigue Using Deep Learning and Mediapipe*
- Pahariya et al. (2024). *Driver Drowsiness Detection using MobileNetV2 with Transfer Learning*
