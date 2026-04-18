"""
Action Unit (AU) Estimator
Estimates facial Action Units from MediaPipe Face Mesh landmarks.
Uses geometric relationships between landmarks to approximate AU intensities.

Key AUs for pain (Prkachin & Solomon, 1992):
  AU4  - Brow Lowerer
  AU6  - Cheek Raiser  
  AU7  - Lid Tightener
  AU9  - Nose Wrinkler
  AU10 - Upper Lip Raiser
  AU43 - Eyes Closed

PSPI = AU4 + max(AU6, AU7) + max(AU9, AU10) + AU43
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class AUEstimation:
    """Stores estimated Action Unit intensities."""
    au4: float = 0.0     # Brow Lowerer
    au6: float = 0.0     # Cheek Raiser
    au7: float = 0.0     # Lid Tightener
    au9: float = 0.0     # Nose Wrinkler
    au10: float = 0.0    # Upper Lip Raiser
    au43: float = 0.0    # Eyes Closed
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "AU4": round(self.au4, 2),
            "AU6": round(self.au6, 2),
            "AU7": round(self.au7, 2),
            "AU9": round(self.au9, 2),
            "AU10": round(self.au10, 2),
            "AU43": round(self.au43, 2),
        }
    
    def compute_pspi(self) -> float:
        """Compute PSPI pain score from Action Units."""
        pspi = (
            self.au4 +
            max(self.au6, self.au7) +
            max(self.au9, self.au10) +
            self.au43
        )
        return round(max(0.0, min(pspi, 16.0)), 2)


class AUEstimator:
    """
    Estimates Action Unit intensities from MediaPipe Face Mesh landmarks.
    
    Uses geometric ratios between key facial landmarks to approximate
    the intensity of each Action Unit on a 0-5 scale.
    
    Reference landmark indices from MediaPipe Face Mesh (468 points):
    https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
    """
    
    # === MediaPipe Face Mesh Landmark Indices ===
    
    # Eyebrows
    LEFT_EYEBROW_TOP = [70, 63, 105, 66, 107]
    LEFT_EYEBROW_BOTTOM = [46, 53, 52, 65, 55]
    RIGHT_EYEBROW_TOP = [300, 293, 334, 296, 336]
    RIGHT_EYEBROW_BOTTOM = [276, 283, 282, 295, 285]
    
    # Eyes
    LEFT_EYE_TOP = [159, 158, 157, 173, 155]
    LEFT_EYE_BOTTOM = [145, 144, 163, 7, 154]
    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    
    RIGHT_EYE_TOP = [386, 385, 384, 398, 382]
    RIGHT_EYE_BOTTOM = [374, 373, 390, 249, 381]
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_INNER = 362
    
    # Nose
    NOSE_TIP = 1
    NOSE_BRIDGE = 6
    NOSE_LEFT = 98
    NOSE_RIGHT = 327
    LEFT_NOSTRIL = 48
    RIGHT_NOSTRIL = 278
    
    # Mouth / Lips
    UPPER_LIP_TOP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    UPPER_LIP_BOTTOM = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
    LOWER_LIP_TOP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
    LOWER_LIP_BOTTOM = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
    
    # Face contour reference points
    CHIN = 152
    FOREHEAD_TOP = 10
    LEFT_CHEEK = 234
    RIGHT_CHEEK = 454
    
    # Glabella (between eyebrows)
    GLABELLA = [9, 8, 168]
    
    def __init__(self):
        """Initialize with calibration values (will be updated at runtime)."""
        self._baseline_ear = None   # Baseline Eye Aspect Ratio
        self._baseline_bh = None    # Baseline Brow Height
        self._calibration_frames = 0
        self._calibrating = True
        self._calibration_target = 30  # Frames to calibrate
        
        self._ear_history = []
        self._bh_history = []
    
    def _dist(self, landmarks: np.ndarray, idx1: int, idx2: int) -> float:
        """Euclidean distance between two landmarks."""
        return np.linalg.norm(landmarks[idx1] - landmarks[idx2])
    
    def _multi_dist(self, landmarks: np.ndarray, indices_top: list, indices_bottom: list) -> float:
        """Average distance between two sets of landmarks."""
        distances = []
        for top, bottom in zip(indices_top, indices_bottom):
            distances.append(self._dist(landmarks, top, bottom))
        return np.mean(distances)
    
    def _eye_aspect_ratio(self, landmarks: np.ndarray, 
                           top_indices: list, bottom_indices: list,
                           outer_idx: int, inner_idx: int) -> float:
        """
        Compute Eye Aspect Ratio (EAR).
        EAR = (sum of vertical distances) / (2 * horizontal distance)
        Lower EAR = more closed eye.
        """
        vertical = self._multi_dist(landmarks, top_indices, bottom_indices)
        horizontal = self._dist(landmarks, outer_idx, inner_idx)
        if horizontal < 1e-6:
            return 0.0
        return vertical / horizontal
    
    def _brow_height(self, landmarks: np.ndarray, 
                      brow_indices: list, eye_top_indices: list) -> float:
        """Distance between eyebrow and upper eyelid (normalized)."""
        brow_dist = self._multi_dist(landmarks, brow_indices, eye_top_indices)
        face_height = self._dist(landmarks, self.FOREHEAD_TOP, self.CHIN)
        if face_height < 1e-6:
            return 0.0
        return brow_dist / face_height
    
    def _nose_wrinkle_ratio(self, landmarks: np.ndarray) -> float:
        """Estimate nose wrinkle intensity from nostril-to-nose-bridge ratio."""
        nostril_width = self._dist(landmarks, self.LEFT_NOSTRIL, self.RIGHT_NOSTRIL)
        nose_length = self._dist(landmarks, self.NOSE_BRIDGE, self.NOSE_TIP)
        if nose_length < 1e-6:
            return 0.0
        return nostril_width / nose_length
    
    def _upper_lip_raise(self, landmarks: np.ndarray) -> float:
        """Estimate upper lip raiser from lip-to-nose distance."""
        lip_top = np.mean([landmarks[i] for i in [0, 37, 267]], axis=0)
        nose_bottom = landmarks[self.NOSE_TIP]
        face_height = self._dist(landmarks, self.FOREHEAD_TOP, self.CHIN)
        
        dist = np.linalg.norm(lip_top - nose_bottom)
        if face_height < 1e-6:
            return 0.0
        return dist / face_height
    
    def _cheek_raise(self, landmarks: np.ndarray) -> float:
        """Estimate cheek raise from lower eyelid position."""
        left_lower = np.mean([landmarks[i] for i in self.LEFT_EYE_BOTTOM], axis=0)
        right_lower = np.mean([landmarks[i] for i in self.RIGHT_EYE_BOTTOM], axis=0)
        left_cheek = landmarks[self.LEFT_CHEEK]
        right_cheek = landmarks[self.RIGHT_CHEEK]
        
        left_dist = np.linalg.norm(left_lower - left_cheek)
        right_dist = np.linalg.norm(right_lower - right_cheek)
        face_width = self._dist(landmarks, self.LEFT_CHEEK, self.RIGHT_CHEEK)
        
        if face_width < 1e-6:
            return 0.0
        return (left_dist + right_dist) / (2 * face_width)
    
    def _scale_to_au(self, value: float, baseline: float, 
                      sensitivity: float = 1.0, invert: bool = False) -> float:
        """Scale a raw measurement to AU intensity (0-5)."""
        if baseline < 1e-6:
            return 0.0
        
        if invert:
            deviation = (baseline - value) / baseline
        else:
            deviation = (value - baseline) / baseline
        
        # Scale: small deviations = low AU, large = high AU
        au_value = max(0.0, deviation * sensitivity * 5.0)
        return min(5.0, au_value)
    
    def estimate(self, landmarks: np.ndarray) -> AUEstimation:
        """
        Estimate Action Unit intensities from face landmarks.
        
        Args:
            landmarks: (468, 3) or (468, 2) normalized face landmarks
            
        Returns:
            AUEstimation with AU intensities (0-5 scale)
        """
        if landmarks.shape[1] == 2:
            # Add z=0 if only 2D landmarks
            landmarks = np.column_stack([landmarks, np.zeros(len(landmarks))])
        
        # --- Compute raw measurements ---
        
        # Eye Aspect Ratios (for AU43 - eye closure)
        left_ear = self._eye_aspect_ratio(
            landmarks, self.LEFT_EYE_TOP, self.LEFT_EYE_BOTTOM,
            self.LEFT_EYE_OUTER, self.LEFT_EYE_INNER
        )
        right_ear = self._eye_aspect_ratio(
            landmarks, self.RIGHT_EYE_TOP, self.RIGHT_EYE_BOTTOM,
            self.RIGHT_EYE_OUTER, self.RIGHT_EYE_INNER
        )
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Brow Heights (for AU4 - brow lowerer)
        left_bh = self._brow_height(
            landmarks, self.LEFT_EYEBROW_BOTTOM, self.LEFT_EYE_TOP
        )
        right_bh = self._brow_height(
            landmarks, self.RIGHT_EYEBROW_BOTTOM, self.RIGHT_EYE_TOP
        )
        avg_bh = (left_bh + right_bh) / 2.0
        
        # Nose wrinkle ratio (for AU9)
        nose_ratio = self._nose_wrinkle_ratio(landmarks)
        
        # Upper lip raise (for AU10)
        lip_raise = self._upper_lip_raise(landmarks)
        
        # Cheek raise (for AU6)
        cheek_raise = self._cheek_raise(landmarks)
        
        # --- Calibration (first N frames = neutral baseline) ---
        if self._calibrating:
            self._ear_history.append(avg_ear)
            self._bh_history.append(avg_bh)
            self._calibration_frames += 1
            
            if self._calibration_frames >= self._calibration_target:
                self._baseline_ear = np.mean(self._ear_history)
                self._baseline_bh = np.mean(self._bh_history)
                self._calibrating = False
                self._ear_history.clear()
                self._bh_history.clear()
            
            # During calibration, return zero AUs
            return AUEstimation()
        
        # --- Scale to AU intensities ---
        
        # AU4: Brow Lowerer (brow moves DOWN = lower brow height)
        au4 = self._scale_to_au(avg_bh, self._baseline_bh, sensitivity=8.0, invert=True)
        
        # AU6: Cheek Raiser (cheek moves UP)
        au6 = self._scale_to_au(cheek_raise, 0.3, sensitivity=3.0, invert=True)
        
        # AU7: Lid Tightener (narrower eye opening)
        au7 = self._scale_to_au(avg_ear, self._baseline_ear, sensitivity=5.0, invert=True)
        
        # AU9: Nose Wrinkler
        au9 = self._scale_to_au(nose_ratio, 0.8, sensitivity=3.0, invert=False)
        
        # AU10: Upper Lip Raiser (lip moves UP toward nose = smaller distance)
        au10 = self._scale_to_au(lip_raise, 0.12, sensitivity=5.0, invert=True)
        
        # AU43: Eyes Closed (very low EAR)
        if avg_ear < self._baseline_ear * 0.5:
            au43 = self._scale_to_au(avg_ear, self._baseline_ear, sensitivity=8.0, invert=True)
        else:
            au43 = 0.0
        
        return AUEstimation(
            au4=au4, au6=au6, au7=au7,
            au9=au9, au10=au10, au43=au43
        )
    
    def reset_calibration(self):
        """Reset calibration to re-establish baseline."""
        self._baseline_ear = None
        self._baseline_bh = None
        self._calibration_frames = 0
        self._calibrating = True
        self._ear_history.clear()
        self._bh_history.clear()
    
    @property
    def is_calibrated(self) -> bool:
        return not self._calibrating


# Quick test
if __name__ == "__main__":
    est = AUEstimation(au4=2.0, au6=1.0, au7=1.5, au9=0.5, au10=1.0, au43=0.0)
    print(f"AU values: {est.to_dict()}")
    print(f"PSPI Score: {est.compute_pspi()}")
    # Expected: 2.0 + max(1.0, 1.5) + max(0.5, 1.0) + 0.0 = 4.5
