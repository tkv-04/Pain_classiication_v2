# 🧠 Pain Classification System — Project Tracker

> **Facial Expression-Based Pain Classification for Raspberry Pi 5**  
> Internship Project @ Premana Healthcare  
> Started: 2026-04-10 | Deadline: ~2026-04-17

---

## 📋 Project Overview

| Field | Detail |
|---|---|
| **Goal** | Real-time facial pain detection via Pi Camera Module 3 → classify into multi-level pain scale |
| **Target Hardware** | Raspberry Pi 5 + Pi Camera Module 3 |
| **Training Hardware** | Windows PC, RTX 4060 (8GB VRAM), CUDA |
| **Output** | Web dashboard with live camera feed + pain level display |
| **Framework** | PyTorch (training) → ONNX → TFLite (Pi deployment) |
| **Timeline** | ~5 days remaining |

---

## 🏗️ Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐    ┌──────────────┐
│  Pi Camera   │───▶│ Face Detect  │───▶│ Pain Classifier │───▶│  Dashboard   │
│  Module 3    │    │ (MediaPipe)  │    │ (MobileNetV2)   │    │  (Flask+WS)  │
└─────────────┘    └──────────────┘    └─────────────────┘    └──────────────┘
```

### Dual-Mode Design
1. **Rule-Based Mode** (no dataset needed): MediaPipe Face Mesh → Action Unit estimation → PSPI formula → pain level
2. **ML Mode** (with dataset): MobileNetV2 fine-tuned on pain images → TFLite for Pi

---

## 📊 Pain Scale

| Level | Label | PSPI Score Range | Color |
|---|---|---|---|
| 0 | No Pain | 0 | 🟢 Green |
| 1 | Mild | 1–3 | 🟡 Yellow |
| 2 | Moderate | 4–6 | 🟠 Orange |  
| 3 | Severe | 7+ | 🔴 Red |

> **PSPI (Prkachin & Solomon Pain Intensity)** = AU4 + max(AU6,AU7) + max(AU9,AU10) + AU43  
> This is the clinical gold standard for facial pain measurement.

---

## 📦 Dataset Strategy

### Dataset 1: IFEPI (Infant Facial Expression of Pain Intensity)
- 25,000 images, 120 infants, 4 pain levels (No/Mild/Moderate/Severe)
- **Source**: Zenodo (CC-BY-SA 4.0)
- **Link**: https://zenodo.org/records/14011791
- **Status**: ✅ Free download, no application needed

### Dataset 2: Pain Detection - Face Expressions (Kaggle)
- 27,620 files, ~3 GB, adult pain expressions
- **Source**: Kaggle
- **Link**: https://www.kaggle.com/datasets/sammay594/pain-detection-face-expressions
- **Status**: ✅ Free download with Kaggle account

### Approach: Combined Training
- Both datasets merged into unified 4-class structure
- Patient-wise train/val/test split (75/15/10)
- Class-weighted sampling for imbalance handling

### Fallback: Rule-Based (No Dataset Needed)
- MediaPipe Face Mesh → 468 facial landmarks
- Estimate Action Units from landmark geometry
- Apply PSPI formula for pain scoring
- **Status**: ✅ Implemented

---

## 🗓️ Daily Progress Log

### Day 1–2 (Apr 10–11) — ✅ DONE
- [x] Initial research and project scoping
- [x] Defined requirements with mentor/supervisor
- [x] Set up project structure
- [x] Dataset research (Kaggle, Zenodo, academic repos)
- [x] Selected datasets: IFEPI + Kaggle combined
- [x] Created all core source files:
  - face_detector.py — MediaPipe Face Mesh (468 landmarks)
  - au_estimator.py — Action Unit estimation with PSPI formula
  - pain_classifier.py — Dual-mode classifier (rule-based + ML)
  - pipeline.py — End-to-end inference with frame annotation
  - model.py — MobileNetV2 architecture
- [x] Created training pipeline:
  - dataset.py — Unified loader with class-weighted sampling
  - train.py — Full training loop with CUDA, TensorBoard, early stopping
  - export.py — PyTorch → ONNX → TFLite conversion
- [x] Created web dashboard:
  - Flask + SocketIO backend with live video streaming
  - Premium dark medical-themed UI with glassmorphism
  - Real-time pain gauge, AU bars, history chart
- [x] Created deployment scripts (Pi setup, dataset download)

### Day 3 (Apr 12) — ✅ DONE
- [x] Downloaded IFEPI dataset from Zenodo (8,000 images, 4 classes)
- [x] Downloaded Kaggle Pain Detection dataset (5,320 images, 4 categories)
- [x] Combined and preprocessed: 13,320 total images → train/val/test split
- [x] Fixed MediaPipe for new Tasks API (0.10.33+)
- [x] Tested rule-based pipeline on webcam — working!
- [x] Trained MobileNetV2 on combined dataset:
  - 50 epochs on RTX 4060 (CUDA)
  - **Best Val F1: 0.832 (83.2%)**
  - Strong diagonal confusion matrix
  - Severe Pain: 88% accuracy (best class)
- [x] Exported model to ONNX (11.5 MB)
- [x] Dashboard running and verified:
  - Premium dark medical theme with glassmorphism
  - Real-time pain gauge, AU bars, history chart
  - WebSocket video streaming

### Day 4 (Apr 13) — 🔄 NEXT
- [ ] Test ML mode in dashboard with webcam
- [ ] Pi 5 deployment & camera integration
- [ ] End-to-end testing on Pi
- [ ] Add session logging/recording

### Day 5 (Apr 14)
- [ ] Polish & bug fixes
- [ ] Performance optimization for Pi
- [ ] Documentation & demo preparation

### Day 6 (Apr 15) — Buffer
- [ ] Final testing
- [ ] Presentation preparation
- [ ] Project handoff

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Face Detection | MediaPipe Face Mesh |
| Pain Classification | MobileNetV2 (PyTorch) / Rule-based PSPI |
| Model Export | ONNX → TFLite |
| Web Dashboard | Flask + Flask-SocketIO |
| Live Video | OpenCV + WebSocket streaming |
| Frontend | HTML/CSS/JS + Chart.js |
| Pi Camera | picamera2 library |
| Training | PyTorch + CUDA (RTX 4060) |

---

## 📁 Project Structure

```
Pain_classification/
├── CLAUDE.md                     # This file — project tracker
├── README.md                     # Project documentation
├── requirements.txt              # Training dependencies (Windows)
├── requirements-pi.txt           # Pi deployment dependencies
├── config.yaml                   # Global configuration
│
├── src/                          # Core source code
│   ├── __init__.py
│   ├── face_detector.py          # MediaPipe face detection
│   ├── au_estimator.py           # Action Unit estimation from landmarks
│   ├── pain_classifier.py        # Pain classification (rule-based + ML)
│   ├── pipeline.py               # Full inference pipeline
│   └── model.py                  # MobileNetV2 model definition
│
├── training/                     # Training code (runs on Windows)
│   ├── train.py                  # Training script
│   ├── dataset.py                # Dataset loader
│   ├── augmentation.py           # Data augmentation
│   └── export.py                 # Export to TFLite/ONNX
│
├── dashboard/                    # Web dashboard
│   ├── app.py                    # Flask application
│   ├── camera.py                 # Camera handler (webcam + picamera2)
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── css/
│       │   └── style.css
│       └── js/
│           └── main.js
│
├── data/                         # Dataset storage
│   ├── raw/
│   └── processed/
│
├── models/                       # Saved models
│   └── saved/
│
├── scripts/                      # Utility scripts
│   ├── setup_pi.sh               # Pi setup script
│   └── download_dataset.py       # Dataset downloader
│
└── tests/
    └── test_pipeline.py
```

---

## 🔄 Update Log

| Date | Update | Status |
|---|---|---|
| 2026-04-11 | Project initialized, requirements defined | ✅ |
| 2026-04-11 | Architecture decided: dual-mode (rule-based + ML) | ✅ |
| 2026-04-11 | Dataset research: found IFEPI (Zenodo) + Kaggle datasets | ✅ |
| 2026-04-11 | All core source files created (face_detector, au_estimator, pain_classifier, pipeline, model) | ✅ |
| 2026-04-11 | Training pipeline created (dataset loader, train script, export) | ✅ |
| 2026-04-11 | Web dashboard created (Flask + SocketIO + Chart.js) | ✅ |
| 2026-04-11 | Deployment scripts created (Pi setup, dataset download) | ✅ |
| 2026-04-11 | README and full project documentation created | ✅ |

---

## ❓ Open Questions

1. ~~Dataset selection~~ → Decided: UNBC-McMaster (primary), rule-based fallback
2. ~~Pain scale~~ → Decided: 4 levels (None/Mild/Moderate/Severe)
3. ~~Architecture~~ → Decided: MobileNetV2 + MediaPipe
4. Dataset access — need to apply ASAP
5. Pi OS version — Raspberry Pi OS Bookworm?
6. Network setup — Pi on same network as dashboard viewers?

---

## 📚 Key References

1. Prkachin, K.M. (1992). "The consistency of facial expressions of pain" — PSPI formula
2. Lucey et al. (2011). "Painful data: The UNBC-McMaster shoulder pain expression archive database"
3. Howard et al. (2017). "MobileNets: Efficient CNNs for Mobile Vision Applications"
4. MediaPipe Face Mesh documentation: https://google.github.io/mediapipe/solutions/face_mesh
