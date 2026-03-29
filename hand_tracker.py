"""
hand_tracker.py
---------------
Wraps MediaPipe Hands (Tasks API) to detect and expose hand landmark data.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import List, Tuple
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

@dataclass
class HandData:
    landmarks: object
    handedness: str
    pixel_landmarks: List[Tuple[int, int]] = field(default_factory=list)
    wrist_pos: Tuple[int, int] = (0, 0)
    wrist_norm: Tuple[float, float] = (0.0, 0.0)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
    (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)
]

class HandTracker:
    WRIST = 0

    def __init__(self, max_hands: int = 2, detection_confidence: float = 0.6, tracking_confidence: float = 0.5) -> None:
        model_path = os.path.join(os.path.dirname(__file__), "..", "assets", "hand_landmarker.task")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}\nPlease download hand_landmarker.task and place it in the 'assets' folder.")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
            min_tracking_confidence=tracking_confidence,
            running_mode=vision.RunningMode.IMAGE
        )
        self._detector = vision.HandLandmarker.create_from_options(options)

    def process(self, bgr_frame: np.ndarray) -> List[HandData]:
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection_result = self._detector.detect(mp_image)

        if not detection_result.hand_landmarks:
            return []

        detected: List[HandData] = []
        for idx in range(len(detection_result.hand_landmarks)):
            hand_lms = detection_result.hand_landmarks[idx]
            handedness = "Right"
            if len(detection_result.handedness) > idx:
                cats = detection_result.handedness[idx]
                if cats:
                    handedness = cats[0].category_name

            pixel_lms: List[Tuple[int, int]] = []
            for lm in hand_lms:
                pixel_lms.append((int(lm.x * w), int(lm.y * h)))

            detected.append(
                HandData(
                    landmarks=hand_lms,
                    handedness=handedness,
                    pixel_landmarks=pixel_lms,
                    wrist_pos=pixel_lms[self.WRIST],
                    wrist_norm=(
                        float(np.clip(hand_lms[self.WRIST].x, 0.0, 1.0)),
                        float(np.clip(hand_lms[self.WRIST].y, 0.0, 1.0)),
                    ),
                )
            )
        return detected

    def draw_landmarks(self, bgr_frame: np.ndarray, hand: HandData) -> None:
        lms = hand.pixel_landmarks
        for connection in HAND_CONNECTIONS:
            cv2.line(bgr_frame, lms[connection[0]], lms[connection[1]], (200, 200, 200), 2, cv2.LINE_AA)
        for pt in lms:
            cv2.circle(bgr_frame, pt, 5, (80, 240, 80), -1, cv2.LINE_AA)
            cv2.circle(bgr_frame, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "HandTracker": return self
    def __exit__(self, *_) -> None: self.close()