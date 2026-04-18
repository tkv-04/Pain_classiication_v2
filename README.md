# Pain Classification System
## Facial Expression-Based Pain Classification for Raspberry Pi 5

A real-time pain classification system that detects and classifies facial expressions of pain into four levels (None, Mild, Moderate, Severe) using computer vision and deep learning. Designed for deployment on Raspberry Pi 5 with Pi Camera Module 3.

### Project by Premana Healthcare

---

## 🏗️ Architecture

```
Camera → Face Detection (MediaPipe) → AU Estimation → Pain Classification → Web Dashboard
                                                          ↓
                                                   Rule-Based (PSPI)
                                                   or ML (MobileNetV2)
```

### Dual-Mode Design
- **Rule-Based Mode**: Uses MediaPipe facial landmarks to estimate Action Units, then applies the clinically-validated PSPI formula
- **ML Mode**: MobileNetV2 trained on pain datasets, exported to ONNX/TFLite for Pi deployment

## 📊 Pain Scale

| Level | Label | PSPI Range | Color |
|-------|-------|-----------|-------|
| 0 | No Pain | 0 | 🟢 |
| 1 | Mild | 1-3 | 🟡 |
| 2 | Moderate | 4-6 | 🟠 |
| 3 | Severe | 7+ | 🔴 |

## 🚀 Quick Start

### 1. Setup (Windows — Training)

```bash
# Clone the project
cd Pain_classification

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA (RTX 4060)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Download Datasets

```bash
# Download both IFEPI and Kaggle datasets
python scripts/download_dataset.py --source all

# Prepare and split datasets
python training/dataset.py --raw-dir data/raw --processed-dir data/processed
```

### 3. Test Pipeline (Webcam)

```bash
# Rule-based mode — works immediately, no model needed
python -m src.pipeline
```

### 4. Train Model

```bash
# Train MobileNetV2 on combined datasets
python training/train.py --epochs 50 --arch mobilenet_v2 --batch-size 32

# Export to ONNX/TFLite for Pi
python training/export.py --quantize
```

### 5. Run Dashboard

```bash
# Start web dashboard
python dashboard/app.py

# Open in browser: http://localhost:5000
```

### 6. Deploy to Pi

```bash
# Copy project to Pi
scp -r Pain_classification/ pi@<pi-ip>:~/

# SSH into Pi and run setup
ssh pi@<pi-ip>
cd Pain_classification
chmod +x scripts/setup_pi.sh
./scripts/setup_pi.sh
```

## 📁 Project Structure

```
Pain_classification/
├── CLAUDE.md              # Project tracker & updates
├── README.md              # This file
├── config.yaml            # Configuration
├── requirements.txt       # Training deps (Windows)
├── requirements-pi.txt    # Pi deployment deps
├── src/                   # Core pipeline
│   ├── face_detector.py   # MediaPipe face detection
│   ├── au_estimator.py    # Action Unit estimation
│   ├── pain_classifier.py # Pain classification
│   ├── pipeline.py        # End-to-end pipeline
│   └── model.py           # MobileNetV2 model
├── training/              # Training code
│   ├── dataset.py         # Dataset loading
│   ├── train.py           # Training script
│   └── export.py          # Model export
├── dashboard/             # Web dashboard
│   ├── app.py             # Flask server
│   ├── camera.py          # Camera handler
│   ├── templates/
│   └── static/
├── scripts/               # Utilities
│   ├── download_dataset.py
│   └── setup_pi.sh
├── data/                  # Datasets
└── models/                # Saved models
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Face Detection | MediaPipe Face Mesh (468 landmarks) |
| Pain Scoring | PSPI Formula (Prkachin & Solomon) |
| ML Model | MobileNetV2 (PyTorch) |
| Model Export | ONNX + TFLite (INT8 quantized) |
| Dashboard | Flask + Socket.IO + Chart.js |
| Camera | OpenCV (webcam) + picamera2 (Pi) |
| Training GPU | RTX 4060 (CUDA) |

## 📚 References

1. Prkachin, K.M. (1992). "The consistency of facial expressions of pain"
2. Lucey et al. (2011). "UNBC-McMaster Shoulder Pain Expression Archive"
3. Howard et al. (2017). "MobileNets: Efficient CNNs for Mobile Vision"

## 📝 License

This project is for educational and research purposes as part of an internship at Premana Healthcare.
