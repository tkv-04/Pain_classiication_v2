"""
Camera Handler
Unified camera interface for both webcam (OpenCV) and Pi Camera (picamera2).
Auto-detects available camera and provides consistent API.
"""

import cv2
import numpy as np
import platform
import threading
import time
from typing import Optional


class Camera:
    """
    Unified camera interface.
    
    Usage:
        camera = Camera()  # Auto-detects webcam or picamera
        camera.start()
        frame = camera.read()
        camera.stop()
    """
    
    def __init__(
        self,
        source: str = "auto",
        device_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30
    ):
        self.source = source
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        
        self._cap = None
        self._picam = None
        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self.is_active = False
        
        # Auto-detect camera
        if source == "auto":
            self._detect_camera()
    
    def _detect_camera(self):
        """Auto-detect available camera type."""
        # Try Pi Camera first (Linux/Raspberry Pi)
        if platform.system() == "Linux":
            try:
                from picamera2 import Picamera2
                self.source = "picamera"
                print("Detected: Pi Camera")
                return
            except ImportError:
                pass
        
        # Fall back to webcam
        self.source = "webcam"
        print(f"Detected: Webcam (device {self.device_id})")
    
    def start(self):
        """Start camera capture."""
        if self.is_active:
            return
        
        if self.source == "picamera":
            self._start_picamera()
        else:
            self._start_webcam()
        
        self.is_active = True
        self._running = True
        
        # Start capture thread
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        
        print(f"Camera started ({self.source}, {self.width}x{self.height})")
    
    def _start_webcam(self):
        """Initialize OpenCV webcam."""
        self._cap = cv2.VideoCapture(self.device_id)
        if not self._cap.isOpened():
            # Try alternative device IDs
            for alt_id in [0, 1, 2]:
                self._cap = cv2.VideoCapture(alt_id)
                if self._cap.isOpened():
                    self.device_id = alt_id
                    break
        
        if not self._cap.isOpened():
            raise RuntimeError("Could not open webcam")
        
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
    
    def _start_picamera(self):
        """Initialize Pi Camera."""
        try:
            from picamera2 import Picamera2
            
            self._picam = Picamera2()
            config = self._picam.create_preview_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"}
            )
            self._picam.configure(config)
            self._picam.start()
            time.sleep(1)  # Warm-up
            
        except Exception as e:
            print(f"Pi Camera error: {e}. Falling back to webcam.")
            self.source = "webcam"
            self._start_webcam()
    
    def _capture_loop(self):
        """Background thread: continuously capture frames."""
        while self._running:
            try:
                if self.source == "webcam" and self._cap:
                    ret, frame = self._cap.read()
                    if ret:
                        with self._lock:
                            self._frame = frame
                
                elif self.source == "picamera" and self._picam:
                    frame = self._picam.capture_array()
                    # Convert RGB to BGR for OpenCV compatibility
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    with self._lock:
                        self._frame = frame
                
                time.sleep(1.0 / self.fps)
            
            except Exception as e:
                print(f"Camera capture error: {e}")
                time.sleep(0.1)
    
    def read(self) -> Optional[np.ndarray]:
        """Read the latest frame."""
        with self._lock:
            if self._frame is not None:
                return self._frame.copy()
        return None
    
    def stop(self):
        """Stop camera capture."""
        self._running = False
        self.is_active = False
        
        if self._thread:
            self._thread.join(timeout=2)
        
        if self._cap:
            self._cap.release()
            self._cap = None
        
        if self._picam:
            try:
                self._picam.stop()
                self._picam.close()
            except:
                pass
            self._picam = None
        
        self._frame = None
        print("Camera stopped")
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()


if __name__ == "__main__":
    # Quick test
    cam = Camera()
    cam.start()
    
    print("Press 'q' to quit")
    while True:
        frame = cam.read()
        if frame is not None:
            cv2.imshow("Camera Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cam.stop()
    cv2.destroyAllWindows()
