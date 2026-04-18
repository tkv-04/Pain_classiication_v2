"""
Face Detector Module (MediaPipe Tasks API)
Uses MediaPipe FaceLandmarker for face detection and 478-landmark extraction.
Compatible with MediaPipe 0.10.20+ (new Tasks API).
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from dataclasses import dataclass
from typing import Optional, List, Tuple
from pathlib import Path


@dataclass
class FaceDetection:
    """Represents a single detected face with landmarks."""
    bbox: Tuple[int, int, int, int]          # (x, y, w, h)
    landmarks: np.ndarray                     # (478, 3) normalized landmarks
    landmarks_pixels: np.ndarray              # (478, 2) pixel coordinates
    face_crop: Optional[np.ndarray] = None    # Cropped & aligned face image
    confidence: float = 0.0


class FaceDetector:
    """
    Detects faces and extracts facial landmarks using MediaPipe FaceLandmarker (Tasks API).
    
    Usage:
        detector = FaceDetector()
        detections = detector.detect(frame)
        for det in detections:
            print(det.landmarks.shape)  # (478, 3)
    """
    
    # Key landmark indices
    NOSE_TIP = 1
    LEFT_EYE_OUTER = 33
    RIGHT_EYE_OUTER = 263
    LEFT_EYE_INNER = 133
    RIGHT_EYE_INNER = 362
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        max_num_faces: int = 1,
        crop_size: int = 224,
        crop_margin: float = 0.3
    ):
        self.crop_size = crop_size
        self.crop_margin = crop_margin
        
        # Find model file
        if model_path is None:
            # Search in common locations
            search_paths = [
                Path("models/face_landmarker.task"),
                Path(__file__).parent.parent / "models" / "face_landmarker.task",
            ]
            for p in search_paths:
                if p.exists():
                    model_path = str(p)
                    break
            
            if model_path is None:
                raise FileNotFoundError(
                    "face_landmarker.task not found. Download it from:\n"
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                    "face_landmarker/float16/1/face_landmarker.task\n"
                    "Place it in the models/ directory."
                )
        
        # Create FaceLandmarker
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        print(f"FaceLandmarker loaded from: {model_path}")
    
    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        """
        Detect faces in a BGR frame.
        
        Args:
            frame: BGR image (H, W, 3)
            
        Returns:
            List of FaceDetection objects
        """
        h, w = frame.shape[:2]
        
        # Convert BGR to RGB and create MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect
        result = self.landmarker.detect(mp_image)
        
        detections = []
        
        if result.face_landmarks:
            for face_landmarks in result.face_landmarks:
                # Extract normalized landmarks
                landmarks = np.array([
                    [lm.x, lm.y, lm.z] for lm in face_landmarks
                ])
                
                # Convert to pixel coordinates
                landmarks_px = np.array([
                    [int(lm.x * w), int(lm.y * h)] for lm in face_landmarks
                ])
                
                # Calculate bounding box from landmarks
                x_min = max(0, int(landmarks_px[:, 0].min()))
                y_min = max(0, int(landmarks_px[:, 1].min()))
                x_max = min(w, int(landmarks_px[:, 0].max()))
                y_max = min(h, int(landmarks_px[:, 1].max()))
                
                # Add margin
                margin_x = int((x_max - x_min) * self.crop_margin)
                margin_y = int((y_max - y_min) * self.crop_margin)
                x_min = max(0, x_min - margin_x)
                y_min = max(0, y_min - margin_y)
                x_max = min(w, x_max + margin_x)
                y_max = min(h, y_max + margin_y)
                
                bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
                
                # Crop and resize face
                face_crop = frame[y_min:y_max, x_min:x_max]
                if face_crop.size > 0:
                    face_crop = cv2.resize(face_crop, (self.crop_size, self.crop_size))
                else:
                    face_crop = np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
                
                detection = FaceDetection(
                    bbox=bbox,
                    landmarks=landmarks,
                    landmarks_pixels=landmarks_px,
                    face_crop=face_crop,
                    confidence=0.9
                )
                detections.append(detection)
        
        return detections
    
    def draw_landmarks(
        self,
        frame: np.ndarray,
        detection: FaceDetection,
        draw_mesh: bool = False,
        draw_contours: bool = True,
        draw_bbox: bool = True
    ) -> np.ndarray:
        """Draw face detection results on frame."""
        annotated = frame.copy()
        
        if draw_bbox:
            x, y, w, h = detection.bbox
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        if draw_contours:
            # Draw key facial contour points
            key_indices = [
                # Jaw line
                10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
                # Eyes
                33, 133, 362, 263,
                # Eyebrows  
                70, 63, 105, 66, 107, 300, 293, 334, 296, 336,
                # Nose
                1, 2, 98, 327,
                # Mouth
                61, 291, 0, 17, 78, 308
            ]
            for idx in key_indices:
                if idx < len(detection.landmarks_pixels):
                    px, py = detection.landmarks_pixels[idx]
                    cv2.circle(annotated, (px, py), 1, (0, 255, 0), -1)
        
        return annotated
    
    def get_eye_centers(self, landmarks_px: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get left and right eye centers from landmarks."""
        left_eye = np.mean(landmarks_px[[33, 133, 159, 145]], axis=0).astype(int)
        right_eye = np.mean(landmarks_px[[362, 263, 386, 374]], axis=0).astype(int)
        return left_eye, right_eye
    
    def close(self):
        """Release resources."""
        if self.landmarker:
            self.landmarker.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()


# Quick test
if __name__ == "__main__":
    print("Testing Face Detector with webcam...")
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        detections = detector.detect(frame)
        
        for det in detections:
            frame = detector.draw_landmarks(frame, det)
            x, y, w, h = det.bbox
            cv2.putText(frame, f"Face ({det.landmarks.shape[0]} pts)",
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.putText(frame, f"Faces: {len(detections)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Face Detector Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("Done!")
