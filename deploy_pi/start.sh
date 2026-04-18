#!/bin/bash
# Start Pain Classification Dashboard
cd "$(dirname "$0")"

# Activate venv if available
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "Starting PainVision Dashboard..."
echo "Open browser: http://$(hostname -I | awk '{print $1}'):5000"
python3 dashboard/app.py
