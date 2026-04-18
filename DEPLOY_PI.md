# Raspberry Pi 5 Deployment Guide — PainVision

## What You Need
- Raspberry Pi 5 with Raspberry Pi OS (64-bit Bookworm)
- Pi Camera Module 3 (connected via ribbon cable)
- MicroSD card (16GB+)
- Network connection (WiFi or Ethernet)
- Power supply (USB-C, 5V/5A recommended)

---

## Step 1: Transfer Files to Pi

From your **Windows PC**, open PowerShell:

```powershell
# Option A: Using SCP (if SSH is enabled on Pi)
scp -r "c:\Users\thoma\Documents\personal Projects\Internship\Premana\Pain_classiication\deploy_pi\*" pi@<PI_IP>:~/pain_classifier/

# Option B: Using USB drive
# Copy the deploy_pi/ folder to a USB stick, then on Pi:
# cp -r /media/pi/USB_DRIVE/deploy_pi/* ~/pain_classifier/
```

> **Find your Pi's IP:** On the Pi, run `hostname -I`

---

## Step 2: Enable Pi Camera

On the Pi, open terminal:

```bash
# Enable camera interface
sudo raspi-config
# Navigate to: Interface Options -> Camera -> Enable
# Reboot when prompted

# Verify camera works
libcamera-hello --timeout 3000
```

---

## Step 3: Install Dependencies

```bash
cd ~/pain_classifier

# Update system packages
sudo apt update && sudo apt upgrade -y

# Install system-level dependencies
sudo apt install -y python3-pip python3-venv python3-opencv \
    libatlas-base-dev libopenblas-dev libjpeg-dev libpng-dev \
    libcamera-dev python3-picamera2 python3-libcamera

# Create virtual environment (with system packages for picamera2)
python3 -m venv venv --system-site-packages
source venv/bin/activate

# Install Python packages
pip install -r requirements-pi.txt
```

> **Note:** `--system-site-packages` is needed so the venv can access `picamera2` which is installed system-wide on Pi OS.

---

## Step 4: Verify Setup

```bash
cd ~/pain_classifier
source venv/bin/activate

# Test imports
python3 -c "
import cv2; print(f'OpenCV: {cv2.__version__}')
import mediapipe; print(f'MediaPipe: {mediapipe.__version__}')
import numpy; print(f'NumPy: {numpy.__version__}')
import flask; print(f'Flask: {flask.__version__}')
print('All imports OK!')
"

# Test TFLite model
python3 -c "
try:
    import tflite_runtime.interpreter as tflite
    interp = tflite.Interpreter(model_path='models/saved/pain_model.tflite')
    interp.allocate_tensors()
    print(f'TFLite model loaded OK')
    print(f'  Input: {interp.get_input_details()[0][\"shape\"]}')
    print(f'  Output: {interp.get_output_details()[0][\"shape\"]}')
except ImportError:
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path='models/saved/pain_model.tflite')
    interp.allocate_tensors()
    print('TFLite via TF loaded OK')
"

# Test camera
python3 -c "
from picamera2 import Picamera2
cam = Picamera2()
cfg = cam.create_preview_configuration(main={'size': (640, 480)})
cam.configure(cfg)
cam.start()
import time; time.sleep(2)
cam.stop()
print('Camera OK!')
"
```

---

## Step 5: Launch Dashboard

```bash
cd ~/pain_classifier
source venv/bin/activate

# Start the dashboard
python3 dashboard/app.py
```

Then open a browser on **any device on the same network**:
```
http://<PI_IP>:5000
```

Click **Start** to begin real-time pain monitoring.

---

## Step 6: Auto-Start on Boot (Optional)

Create a systemd service so PainVision starts automatically:

```bash
sudo tee /etc/systemd/system/painvision.service << 'EOF'
[Unit]
Description=PainVision Pain Classification Dashboard
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/pain_classifier
ExecStart=/home/pi/pain_classifier/venv/bin/python3 dashboard/app.py
Restart=always
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

# Enable and start
sudo systemctl enable painvision
sudo systemctl start painvision

# Check status
sudo systemctl status painvision

# View logs
journalctl -u painvision -f
```

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `Camera not detected` | Run `sudo raspi-config` → Interface Options → Camera → Enable, then reboot |
| `libcamera error` | Run `sudo apt install python3-libcamera python3-picamera2` |
| `MediaPipe crash` | Make sure you're on 64-bit Pi OS: `uname -m` should show `aarch64` |
| `TFLite import error` | Try `pip install tflite-runtime` or use ONNX model by editing config.yaml |
| `Port 5000 in use` | Change port in config.yaml or run `sudo fuser -k 5000/tcp` |
| `Low FPS` | Edit config.yaml: reduce `width` to 480, `height` to 360, `fps` to 10 |

---

## File Structure on Pi

```
~/pain_classifier/
├── config.yaml          # Pi config (TFLite mode, auto camera)
├── requirements-pi.txt
├── start.sh             # Quick-start script
├── src/                 # Core pipeline
├── dashboard/           # Web UI
│   ├── app.py
│   ├── camera.py
│   ├── templates/
│   └── static/
├── models/
│   ├── saved/
│   │   ├── pain_model.tflite   (5.5 MB)
│   │   └── pain_model.onnx     (11 MB)
│   └── face_landmarker.task    (3.6 MB)
└── logs/
```
