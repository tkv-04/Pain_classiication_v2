#!/bin/bash
# ============================================================
# Raspberry Pi 5 Setup Script
# Sets up the pain classification system on Pi
# ============================================================

set -e

echo "============================================"
echo "Pain Classification System — Pi 5 Setup"
echo "============================================"

# === Update system ===
echo ""
echo "[1/7] Updating system packages..."
sudo apt update && sudo apt upgrade -y

# === Install system dependencies ===
echo ""
echo "[2/7] Installing system dependencies..."
sudo apt install -y \
    python3-pip \
    python3-venv \
    python3-opencv \
    libcamera-dev \
    libcap-dev \
    libatlas-base-dev \
    libhdf5-dev \
    libjasper-dev \
    libqtgui4 \
    libqt4-test \
    libopenblas-dev \
    libjpeg-dev \
    zlib1g-dev \
    unrar

# === Enable camera ===
echo ""
echo "[3/7] Checking camera..."
if vcgencmd get_camera 2>/dev/null | grep -q "detected=1"; then
    echo "  Camera detected ✅"
else
    echo "  ⚠️  Camera not detected. Make sure it's connected and enabled in raspi-config."
    echo "  Run: sudo raspi-config → Interface Options → Camera → Enable"
fi

# === Create virtual environment ===
echo ""
echo "[4/7] Creating Python virtual environment..."
cd "$(dirname "$0")/.."
python3 -m venv venv
source venv/bin/activate

# === Install Python dependencies ===
echo ""
echo "[5/7] Installing Python packages..."
pip install --upgrade pip
pip install -r requirements-pi.txt

# === Test camera ===
echo ""
echo "[6/7] Testing camera..."
python3 -c "
from picamera2 import Picamera2
cam = Picamera2()
config = cam.create_preview_configuration(main={'size': (640, 480)})
cam.configure(config)
cam.start()
import time; time.sleep(1)
cam.stop()
cam.close()
print('Camera test: ✅ Pass')
" 2>/dev/null || echo "  Camera test: ⚠️  Failed (picamera2 or camera issue)"

# === Create systemd service (auto-start) ===
echo ""
echo "[7/7] Setting up auto-start service..."
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

sudo tee /etc/systemd/system/pain-classifier.service > /dev/null << EOF
[Unit]
Description=Pain Classification Dashboard
After=network.target

[Service]
Type=simple
User=$(whoami)
WorkingDirectory=${SCRIPT_DIR}
ExecStart=${SCRIPT_DIR}/venv/bin/python ${SCRIPT_DIR}/dashboard/app.py
Restart=always
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable pain-classifier.service

echo ""
echo "============================================"
echo "Setup Complete! ✅"
echo "============================================"
echo ""
echo "To start the dashboard:"
echo "  sudo systemctl start pain-classifier"
echo ""
echo "Or run manually:"
echo "  source venv/bin/activate"
echo "  python dashboard/app.py"
echo ""
echo "Dashboard URL: http://$(hostname -I | awk '{print $1}'):5000"
echo ""
echo "To view logs:"
echo "  sudo journalctl -u pain-classifier -f"
echo "============================================"
