"""
Creates a minimal deployment package for Raspberry Pi.
Only copies files needed for running (no training, no datasets).

Usage:
    python scripts/create_pi_package.py
    
Output:
    deploy_pi/ folder ready to transfer to Pi
"""

import shutil
import os
from pathlib import Path

DEPLOY_DIR = Path("deploy_pi")

# Files/folders to include
INCLUDE = [
    # Core pipeline
    "src/__init__.py",
    "src/face_detector.py",
    "src/au_estimator.py",
    "src/pain_classifier.py",
    "src/pipeline.py",
    "src/model.py",
    
    # Dashboard
    "dashboard/app.py",
    "dashboard/camera.py",
    "dashboard/templates/index.html",
    "dashboard/static/css/style.css",
    "dashboard/static/js/main.js",
    
    # Models (only inference models)
    "models/saved/pain_model.tflite",
    "models/saved/pain_model.onnx",
    "models/face_landmarker.task",
    
    # Config & requirements
    "config-pi.yaml",
    "requirements-pi.txt",
    
    # Setup script
    "scripts/setup_pi.sh",
]


def create_package():
    print("=" * 50)
    print("Creating Pi Deployment Package")
    print("=" * 50)
    
    # Clean previous deploy
    if DEPLOY_DIR.exists():
        shutil.rmtree(DEPLOY_DIR)
    
    total_size = 0
    
    for filepath in INCLUDE:
        src = Path(filepath)
        if not src.exists():
            print(f"  SKIP (not found): {filepath}")
            continue
        
        dst = DEPLOY_DIR / filepath
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        
        size = src.stat().st_size
        total_size += size
        print(f"  + {filepath} ({size / 1024:.1f} KB)")
    
    # Rename config-pi.yaml to config.yaml in deploy folder
    pi_config = DEPLOY_DIR / "config-pi.yaml"
    if pi_config.exists():
        shutil.move(str(pi_config), str(DEPLOY_DIR / "config.yaml"))
        print("  Renamed config-pi.yaml -> config.yaml")
    
    # Create empty directories
    (DEPLOY_DIR / "logs").mkdir(exist_ok=True)
    (DEPLOY_DIR / "logs" / "predictions").mkdir(exist_ok=True)
    
    # Create a simple start script
    start_script = DEPLOY_DIR / "start.sh"
    start_script.write_text("""#!/bin/bash
# Start Pain Classification Dashboard
cd "$(dirname "$0")"

# Activate venv if available
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "Starting PainVision Dashboard..."
echo "Open browser: http://$(hostname -I | awk '{print $1}'):5000"
python3 dashboard/app.py
""")
    
    print(f"\n{'='*50}")
    print(f"Package created: {DEPLOY_DIR}/")
    print(f"Total size: {total_size / (1024*1024):.1f} MB")
    print(f"{'='*50}")
    print(f"\nTransfer to Pi:")
    print(f"  scp -r {DEPLOY_DIR}/ pi@<PI_IP>:~/pain_classifier/")
    print(f"\nThen on Pi:")
    print(f"  cd ~/pain_classifier")
    print(f"  chmod +x scripts/setup_pi.sh start.sh")
    print(f"  ./scripts/setup_pi.sh")
    print(f"  ./start.sh")


if __name__ == "__main__":
    create_package()
