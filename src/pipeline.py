"""
Full Inference Pipeline
Combines face detection, AU estimation, and pain classification into a 
single end-to-end pipeline.
"""

import cv2
import time
import numpy as np
import yaml
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from pathlib import Path

from src.face_detector import FaceDetector, FaceDetection
from src.au_estimator import AUEstimator, AUEstimation
from src.pain_classifier import PainClassifier, PainPrediction, PAIN_LEVELS


@dataclass
class PipelineResult:
    """Complete result from one pipeline frame."""
    timestamp: float
    face_detected: bool = False
    detection: Optional[FaceDetection] = None
    aus: Optional[AUEstimation] = None
    prediction: Optional[PainPrediction] = None
    inference_time_ms: float = 0.0
    annotated_frame: Optional[np.ndarray] = None
    
    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict (for WebSocket)."""
        result = {
            "timestamp": self.timestamp,
            "face_detected": self.face_detected,
            "inference_time_ms": round(self.inference_time_ms, 1),
        }
        if self.prediction:
            result["pain"] = {
                "level": self.prediction.level,
                "label": self.prediction.label,
                "confidence": round(self.prediction.confidence, 3),
                "pspi_score": round(self.prediction.pspi_score, 2),
                "color": self.prediction.color,
            }
        if self.aus:
            result["action_units"] = self.aus.to_dict() if isinstance(self.aus, AUEstimation) else self.aus
        if self.prediction and self.prediction.aus:
            result["action_units"] = self.prediction.aus
        return result


class PainPipeline:
    """
    End-to-end pain classification pipeline.
    
    Flow: Frame → Face Detection → AU Estimation → Pain Classification → Result
    
    Usage:
        pipeline = PainPipeline()
        result = pipeline.process(frame)
        print(result.prediction.label)
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize pipeline from config file."""
        self.config = self._load_config(config_path)
        
        # Initialize components
        face_cfg = self.config.get("face_detection", {})
        self.detector = FaceDetector(
            min_detection_confidence=face_cfg.get("min_detection_confidence", 0.5),
            min_tracking_confidence=face_cfg.get("min_tracking_confidence", 0.5),
            max_num_faces=face_cfg.get("max_num_faces", 1),
            crop_size=self.config.get("training", {}).get("image_size", 224)
        )
        
        self.au_estimator = AUEstimator()
        
        cls_cfg = self.config.get("classification", {})
        self.classifier = PainClassifier(
            mode=cls_cfg.get("mode", "rule_based"),
            model_path=cls_cfg.get("model_path"),
            thresholds=cls_cfg.get("thresholds"),
            smoothing_window=cls_cfg.get("smoothing", {}).get("window_size", 5),
            use_smoothing=cls_cfg.get("smoothing", {}).get("enabled", True)
        )
        
        # Stats tracking
        self._frame_count = 0
        self._fps_buffer = []
        self._last_time = time.time()
        
        print(f"Pipeline initialized (mode: {self.classifier.mode})")
    
    def _load_config(self, config_path: str) -> dict:
        """Load YAML configuration."""
        config_file = Path(config_path)
        if config_file.exists():
            with open(config_file, 'r') as f:
                return yaml.safe_load(f)
        else:
            print(f"Config file not found at {config_path}, using defaults.")
            return {}
    
    def process(self, frame: np.ndarray, annotate: bool = True) -> PipelineResult:
        """
        Process a single frame through the full pipeline.
        
        Args:
            frame: BGR image (H, W, 3)
            annotate: Whether to draw results on frame
            
        Returns:
            PipelineResult with all detection/classification results
        """
        start_time = time.time()
        self._frame_count += 1
        
        result = PipelineResult(timestamp=start_time)
        
        # Step 1: Face Detection
        detections = self.detector.detect(frame)
        
        if not detections:
            result.inference_time_ms = (time.time() - start_time) * 1000
            if annotate:
                result.annotated_frame = self._annotate_no_face(frame)
            return result
        
        # Use first detected face
        detection = detections[0]
        result.face_detected = True
        result.detection = detection
        
        # Step 2: AU Estimation (rule-based mode)
        aus = self.au_estimator.estimate(detection.landmarks)
        result.aus = aus
        
        # Step 3: Pain Classification
        prediction = self.classifier.predict(
            aus=aus,
            face_crop=detection.face_crop
        )
        result.prediction = prediction
        
        # Calculate inference time
        result.inference_time_ms = (time.time() - start_time) * 1000
        
        # Annotate frame
        if annotate:
            result.annotated_frame = self._annotate_frame(frame, result)
        
        return result
    
    def _annotate_frame(self, frame: np.ndarray, result: PipelineResult) -> np.ndarray:
        """Draw detection and classification results on frame."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        
        if result.detection:
            # Draw face landmarks
            annotated = self.detector.draw_landmarks(annotated, result.detection)
            
            # Draw bounding box with pain color
            x, y, bw, bh = result.detection.bbox
            color_hex = result.prediction.color if result.prediction else "#22c55e"
            color_bgr = self._hex_to_bgr(color_hex)
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color_bgr, 2)
        
        if result.prediction:
            pred = result.prediction
            color_bgr = self._hex_to_bgr(pred.color)
            
            # Pain level banner (top)
            banner_h = 60
            overlay = annotated.copy()
            cv2.rectangle(overlay, (0, 0), (w, banner_h), (0, 0, 0), -1)
            annotated = cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0)
            
            # Pain level text
            cv2.putText(annotated, f"{pred.label}", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color_bgr, 3)
            
            # PSPI score
            cv2.putText(annotated, f"PSPI: {pred.pspi_score:.1f}",
                       (w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Confidence bar
            bar_w = int(200 * pred.confidence)
            cv2.rectangle(annotated, (10, banner_h + 5), (10 + bar_w, banner_h + 15), color_bgr, -1)
            cv2.rectangle(annotated, (10, banner_h + 5), (210, banner_h + 15), (100, 100, 100), 1)
            cv2.putText(annotated, f"{pred.confidence:.0%}", (220, banner_h + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # AU values (bottom right)
            if pred.aus:
                y_offset = h - 160
                cv2.putText(annotated, "Action Units:", (w - 200, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                for i, (au_name, au_val) in enumerate(pred.aus.items()):
                    y_pos = y_offset + 20 + i * 20
                    bar_len = int(au_val * 30)
                    cv2.putText(annotated, f"{au_name}: {au_val:.1f}",
                               (w - 200, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                    cv2.rectangle(annotated, (w - 80, y_pos - 10),
                                (w - 80 + bar_len, y_pos - 2), color_bgr, -1)
        
        # FPS counter (bottom left)
        fps = self._calculate_fps()
        cv2.putText(annotated, f"FPS: {fps:.0f} | {result.inference_time_ms:.0f}ms",
                   (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Calibration indicator
        if not self.au_estimator.is_calibrated:
            remaining = self.au_estimator._calibration_target - self.au_estimator._calibration_frames
            cv2.putText(annotated, f"CALIBRATING... ({remaining} frames)",
                       (w // 2 - 150, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        return annotated
    
    def _annotate_no_face(self, frame: np.ndarray) -> np.ndarray:
        """Annotate frame when no face is detected."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        cv2.putText(annotated, "No face detected",
                   (w // 2 - 120, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return annotated
    
    def _hex_to_bgr(self, hex_color: str) -> tuple:
        """Convert hex color to BGR tuple."""
        hex_color = hex_color.lstrip('#')
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
        return (b, g, r)
    
    def _calculate_fps(self) -> float:
        """Calculate running FPS."""
        current_time = time.time()
        self._fps_buffer.append(current_time)
        
        # Keep last 30 frames
        if len(self._fps_buffer) > 30:
            self._fps_buffer.pop(0)
        
        if len(self._fps_buffer) < 2:
            return 0.0
        
        elapsed = self._fps_buffer[-1] - self._fps_buffer[0]
        if elapsed < 1e-6:
            return 0.0
        
        return (len(self._fps_buffer) - 1) / elapsed
    
    def reset(self):
        """Reset pipeline state."""
        self.au_estimator.reset_calibration()
        self.classifier.reset()
        self._frame_count = 0
        self._fps_buffer.clear()
    
    def close(self):
        """Release resources."""
        self.detector.close()


# === Standalone webcam demo ===
def run_webcam_demo(config_path: str = "config.yaml"):
    """Run the pipeline on webcam feed."""
    print("=" * 50)
    print("Pain Classification Pipeline — Webcam Demo")
    print("=" * 50)
    print("Controls:")
    print("  q - Quit")
    print("  r - Reset calibration")
    print("  m - Toggle mode (rule-based / ML)")
    print("=" * 50)
    
    pipeline = PainPipeline(config_path=config_path)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            result = pipeline.process(frame, annotate=True)
            
            if result.annotated_frame is not None:
                cv2.imshow("Pain Classification", result.annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                pipeline.reset()
                print("Pipeline reset!")
            elif key == ord('m'):
                new_mode = "ml" if pipeline.classifier.mode == "rule_based" else "rule_based"
                pipeline.classifier.mode = new_mode
                print(f"Mode switched to: {new_mode}")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pipeline.close()
        print("Pipeline closed.")


if __name__ == "__main__":
    run_webcam_demo()
