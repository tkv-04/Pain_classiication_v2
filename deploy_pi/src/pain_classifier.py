"""
Pain Classifier Module
Supports two modes:
  1. Rule-based: PSPI formula from AU estimations
  2. ML-based: MobileNetV2 model inference (PyTorch or TFLite)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List
from collections import deque
import os

from src.au_estimator import AUEstimation


@dataclass
class PainPrediction:
    """Result of pain classification."""
    level: int                    # 0=None, 1=Mild, 2=Moderate, 3=Severe
    label: str                    # Human-readable label
    confidence: float             # 0.0 - 1.0
    pspi_score: float             # Raw PSPI score (0-16)
    color: str                    # Hex color for display
    aus: Optional[dict] = None    # Action Unit values


# Pain level constants
PAIN_LEVELS = {
    0: {"label": "No Pain", "color": "#22c55e"},
    1: {"label": "Mild Pain", "color": "#eab308"},
    2: {"label": "Moderate Pain", "color": "#f97316"},
    3: {"label": "Severe Pain", "color": "#ef4444"},
}


class PainClassifier:
    """
    Classifies pain from face data using either rule-based PSPI or ML model.
    
    Usage:
        # Rule-based mode
        classifier = PainClassifier(mode="rule_based")
        prediction = classifier.predict_from_aus(au_estimation)
        
        # ML mode
        classifier = PainClassifier(mode="ml", model_path="models/saved/pain_model.onnx")
        prediction = classifier.predict_from_image(face_crop)
    """
    
    def __init__(
        self,
        mode: str = "rule_based",
        model_path: Optional[str] = None,
        thresholds: Optional[dict] = None,
        smoothing_window: int = 5,
        use_smoothing: bool = True
    ):
        self.mode = mode
        self.model_path = model_path
        self.use_smoothing = use_smoothing
        
        # PSPI score thresholds for pain levels
        self.thresholds = thresholds or {
            "no_pain": (0, 0.5),
            "mild": (0.5, 3.0),
            "moderate": (3.0, 6.0),
            "severe": (6.0, 16.0),
        }
        
        # Temporal smoothing buffer
        self._score_buffer = deque(maxlen=smoothing_window)
        self._prediction_buffer = deque(maxlen=smoothing_window)
        
        # Load ML model if needed
        self._model = None
        if mode == "ml" and model_path:
            self._load_model(model_path)
    
    def _load_model(self, model_path: str):
        """Load ML model for inference."""
        if not os.path.exists(model_path):
            print(f"Warning: Model file not found at {model_path}. Falling back to rule-based mode.")
            self.mode = "rule_based"
            return
        
        ext = os.path.splitext(model_path)[1].lower()
        
        if ext == ".tflite":
            try:
                import tflite_runtime.interpreter as tflite
                self._model = tflite.Interpreter(model_path=model_path)
                self._model.allocate_tensors()
                self._model_type = "tflite"
                print(f"Loaded TFLite model from {model_path}")
            except ImportError:
                try:
                    import tensorflow as tf
                    self._model = tf.lite.Interpreter(model_path=model_path)
                    self._model.allocate_tensors()
                    self._model_type = "tflite"
                    print(f"Loaded TFLite model (via TF) from {model_path}")
                except ImportError:
                    print("Warning: TFLite runtime not available. Falling back to rule-based.")
                    self.mode = "rule_based"
        
        elif ext == ".onnx":
            try:
                import onnxruntime as ort
                self._model = ort.InferenceSession(model_path)
                self._model_type = "onnx"
                print(f"Loaded ONNX model from {model_path}")
            except ImportError:
                print("Warning: ONNX Runtime not available. Falling back to rule-based.")
                self.mode = "rule_based"
        
        elif ext in (".pt", ".pth"):
            try:
                import torch
                self._model = torch.jit.load(model_path, map_location="cpu")
                self._model.eval()
                self._model_type = "pytorch"
                print(f"Loaded PyTorch model from {model_path}")
            except Exception as e:
                print(f"Warning: Failed to load PyTorch model: {e}. Falling back to rule-based.")
                self.mode = "rule_based"
    
    def _pspi_to_level(self, pspi_score: float) -> int:
        """Convert PSPI score to pain level (0-3)."""
        if pspi_score < self.thresholds["no_pain"][1]:
            return 0
        elif pspi_score < self.thresholds["mild"][1]:
            return 1
        elif pspi_score < self.thresholds["moderate"][1]:
            return 2
        else:
            return 3
    
    def _level_to_confidence(self, pspi_score: float, level: int) -> float:
        """Estimate confidence based on how far the score is from threshold boundaries."""
        level_names = ["no_pain", "mild", "moderate", "severe"]
        low, high = self.thresholds[level_names[level]]
        
        range_size = high - low
        if range_size < 1e-6:
            return 1.0
        
        # How centered is the score within this level's range?
        position = (pspi_score - low) / range_size
        # Confidence is highest in the middle of the range
        confidence = 1.0 - abs(position - 0.5) * 2.0
        return max(0.3, min(1.0, confidence))
    
    def predict_from_aus(self, aus: AUEstimation) -> PainPrediction:
        """
        Predict pain level from Action Unit estimations (rule-based mode).
        
        Args:
            aus: AUEstimation with AU intensities
            
        Returns:
            PainPrediction with level, label, confidence, and PSPI score
        """
        pspi_score = aus.compute_pspi()
        
        # Apply temporal smoothing
        if self.use_smoothing:
            self._score_buffer.append(pspi_score)
            pspi_score = np.mean(self._score_buffer)
        
        level = self._pspi_to_level(pspi_score)
        confidence = self._level_to_confidence(pspi_score, level)
        
        info = PAIN_LEVELS[level]
        
        return PainPrediction(
            level=level,
            label=info["label"],
            confidence=confidence,
            pspi_score=pspi_score,
            color=info["color"],
            aus=aus.to_dict()
        )
    
    def predict_from_image(self, face_crop: np.ndarray) -> PainPrediction:
        """
        Predict pain level from a face crop image (ML mode).
        
        Args:
            face_crop: (224, 224, 3) BGR face crop
            
        Returns:
            PainPrediction with level, label, and confidence
        """
        if self._model is None:
            raise RuntimeError("No ML model loaded. Use predict_from_aus() for rule-based mode.")
        
        # Preprocess image
        import cv2
        img = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        
        # Normalize with ImageNet stats
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        
        # Run inference
        if self._model_type == "tflite":
            img_batch = np.expand_dims(img, axis=0).astype(np.float32)
            # TFLite expects NHWC
            input_details = self._model.get_input_details()
            output_details = self._model.get_output_details()
            self._model.set_tensor(input_details[0]["index"], img_batch)
            self._model.invoke()
            logits = self._model.get_tensor(output_details[0]["index"])[0]
        
        elif self._model_type == "onnx":
            img_transposed = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            img_batch = np.expand_dims(img_transposed, axis=0).astype(np.float32)
            input_name = self._model.get_inputs()[0].name
            logits = self._model.run(None, {input_name: img_batch})[0][0]
        
        elif self._model_type == "pytorch":
            import torch
            img_transposed = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            img_tensor = torch.from_numpy(img_transposed).unsqueeze(0).float()
            with torch.no_grad():
                logits = self._model(img_tensor).numpy()[0]
        
        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / exp_logits.sum()
        
        level = int(np.argmax(probabilities))
        confidence = float(probabilities[level])
        
        # Apply temporal smoothing
        if self.use_smoothing:
            self._prediction_buffer.append(level)
            # Majority vote
            from collections import Counter
            vote = Counter(self._prediction_buffer)
            level = vote.most_common(1)[0][0]
        
        info = PAIN_LEVELS[level]
        
        return PainPrediction(
            level=level,
            label=info["label"],
            confidence=confidence,
            pspi_score=level * 3.0,  # Approximate PSPI from level
            color=info["color"]
        )
    
    def predict(self, aus: Optional[AUEstimation] = None, 
                face_crop: Optional[np.ndarray] = None) -> PainPrediction:
        """
        Unified prediction interface. Uses the configured mode.
        
        Args:
            aus: AUEstimation (for rule-based mode)
            face_crop: (224, 224, 3) face image (for ML mode)
        """
        if self.mode == "ml" and face_crop is not None and self._model is not None:
            return self.predict_from_image(face_crop)
        elif aus is not None:
            return self.predict_from_aus(aus)
        else:
            return PainPrediction(
                level=0, label="No Pain", confidence=0.0,
                pspi_score=0.0, color=PAIN_LEVELS[0]["color"]
            )
    
    def reset(self):
        """Reset temporal smoothing buffers."""
        self._score_buffer.clear()
        self._prediction_buffer.clear()


# Quick test
if __name__ == "__main__":
    classifier = PainClassifier(mode="rule_based")
    
    # Test with sample AU values
    test_cases = [
        AUEstimation(au4=0.0, au6=0.0, au7=0.0, au9=0.0, au10=0.0, au43=0.0),
        AUEstimation(au4=1.0, au6=0.5, au7=0.5, au9=0.0, au10=0.5, au43=0.0),
        AUEstimation(au4=2.0, au6=1.5, au7=1.5, au9=1.0, au10=1.0, au43=0.0),
        AUEstimation(au4=3.0, au6=2.0, au7=2.5, au9=2.0, au10=1.5, au43=1.0),
    ]
    
    for aus in test_cases:
        pred = classifier.predict_from_aus(aus)
        print(f"PSPI: {pred.pspi_score:.1f} → {pred.label} (confidence: {pred.confidence:.2f})")
