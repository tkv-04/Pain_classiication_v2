"""
Flask Web Dashboard for Pain Classification
Real-time camera feed with pain level display, AU visualization, and history charts.

Usage:
    python dashboard/app.py
"""

import sys
import time
import json
import base64
import threading
from pathlib import Path
from datetime import datetime
from collections import deque

import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
from flask_socketio import SocketIO, emit
from flask_cors import CORS

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import PainPipeline, PipelineResult
from dashboard.camera import Camera


# === Flask App Setup ===
app = Flask(__name__)
app.config['SECRET_KEY'] = 'pain-classification-2026'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# === Global State ===
pipeline = None
camera = None
is_running = False
pain_history = deque(maxlen=300)  # Last 5 minutes at 1 fps
session_start = None


def init_system():
    """Initialize pipeline and camera."""
    global pipeline, camera
    
    config_path = Path(__file__).parent.parent / "config.yaml"
    pipeline = PainPipeline(config_path=str(config_path))
    camera = Camera()
    
    print("System initialized!")


# === Routes ===
@app.route('/')
def index():
    """Main dashboard page."""
    return render_template('index.html')


@app.route('/api/status')
def status():
    """System status endpoint."""
    return jsonify({
        "running": is_running,
        "camera_active": camera.is_active if camera else False,
        "mode": pipeline.classifier.mode if pipeline else "unknown",
        "calibrated": pipeline.au_estimator.is_calibrated if pipeline else False,
        "session_start": session_start.isoformat() if session_start else None,
        "history_length": len(pain_history)
    })


@app.route('/api/history')
def get_history():
    """Get pain history data."""
    return jsonify(list(pain_history))


@app.route('/api/reset', methods=['POST'])
def reset_pipeline():
    """Reset pipeline calibration."""
    if pipeline:
        pipeline.reset()
    return jsonify({"status": "reset"})


@app.route('/api/mode', methods=['POST'])
def switch_mode():
    """Switch classification mode."""
    data = request.json
    new_mode = data.get('mode', 'rule_based')
    if pipeline:
        pipeline.classifier.mode = new_mode
    return jsonify({"mode": new_mode})


# === WebSocket Events ===
@socketio.on('connect')
def on_connect():
    print(f"Client connected: {request.sid}")
    emit('status', {'connected': True})


@socketio.on('disconnect')
def on_disconnect():
    print(f"Client disconnected: {request.sid}")


@socketio.on('start_stream')
def on_start_stream():
    """Start the camera and processing stream."""
    global is_running, session_start
    
    if is_running:
        return
    
    is_running = True
    session_start = datetime.now()
    
    # Start camera
    if camera and not camera.is_active:
        camera.start()
    
    # Start processing in background thread
    thread = threading.Thread(target=process_stream, daemon=True)
    thread.start()
    
    emit('status', {'streaming': True})


@socketio.on('stop_stream')
def on_stop_stream():
    """Stop the camera stream."""
    global is_running
    is_running = False
    
    if camera:
        camera.stop()
    
    emit('status', {'streaming': False})


def process_stream():
    """Background thread: process camera frames and emit results."""
    global is_running
    
    while is_running:
        try:
            frame = camera.read()
            if frame is None:
                time.sleep(0.03)
                continue
            
            # Process through pipeline
            result = pipeline.process(frame, annotate=True)
            
            # Encode annotated frame to JPEG
            if result.annotated_frame is not None:
                _, buffer = cv2.imencode('.jpg', result.annotated_frame, 
                                         [cv2.IMWRITE_JPEG_QUALITY, 70])
                frame_b64 = base64.b64encode(buffer).decode('utf-8')
            else:
                _, buffer = cv2.imencode('.jpg', frame,
                                         [cv2.IMWRITE_JPEG_QUALITY, 70])
                frame_b64 = base64.b64encode(buffer).decode('utf-8')
            
            # Build result data
            result_data = result.to_dict()
            result_data['frame'] = frame_b64
            
            # Store in history
            history_entry = {
                'timestamp': time.time(),
                'level': result.prediction.level if result.prediction else 0,
                'label': result.prediction.label if result.prediction else 'No Pain',
                'pspi': result.prediction.pspi_score if result.prediction else 0,
                'confidence': result.prediction.confidence if result.prediction else 0,
            }
            pain_history.append(history_entry)
            
            # Emit to all clients
            socketio.emit('frame', result_data)
            
            # Throttle to ~15 fps for WebSocket
            time.sleep(0.066)
        
        except Exception as e:
            print(f"Stream error: {e}")
            time.sleep(0.1)


# === Video feed endpoint (alternative to WebSocket) ===
def generate_frames():
    """Generate MJPEG stream."""
    while True:
        if camera and camera.is_active:
            frame = camera.read()
            if frame is not None:
                result = pipeline.process(frame, annotate=True)
                output = result.annotated_frame if result.annotated_frame is not None else frame
                
                _, buffer = cv2.imencode('.jpg', output)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.033)


@app.route('/video_feed')
def video_feed():
    """MJPEG video stream endpoint (fallback)."""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


# === Main ===
if __name__ == '__main__':
    import yaml
    
    config_path = Path(__file__).parent.parent / "config.yaml"
    config = {}
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}
    
    dashboard_cfg = config.get('dashboard', {})
    host = dashboard_cfg.get('host', '0.0.0.0')
    port = dashboard_cfg.get('port', 5000)
    
    init_system()
    
    print(f"\n{'='*50}")
    print(f"Pain Classification Dashboard")
    print(f"URL: http://localhost:{port}")
    print(f"{'='*50}\n")
    
    socketio.run(app, host=host, port=port, debug=False, allow_unsafe_werkzeug=True)
