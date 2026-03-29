"""
gesture_recognizer.py
---------------------
Classifies HandData objects into named gestures and maps hand
position to normalised pitch / volume values.
"""
from __future__ import annotations
from enum import Enum, auto
from typing import Optional
import math
from src.hand_tracker import HandData

class Gesture(Enum):
    PEACE = auto()       # Index + Middle up  → init / calibrate
    PALM_OPEN = auto()   # All 5 fingers up   → activate
    PINCH = auto()       # Thumb ↔ Index close → play sound
    THUMBS_UP = auto()   # Thumb up, fist      → next instrument
    THUMBS_DOWN = auto() # Thumb down, fist    → prev instrument
    NONE = auto()

# MediaPipe landmark indices
WRIST        = 0
THUMB_CMC    = 1;  THUMB_MCP = 2;  THUMB_IP  = 3;  THUMB_TIP  = 4
INDEX_MCP    = 5;  INDEX_PIP = 6;  INDEX_DIP = 7;  INDEX_TIP  = 8
MIDDLE_MCP   = 9;  MIDDLE_PIP= 10; MIDDLE_DIP= 11; MIDDLE_TIP = 12
RING_MCP     = 13; RING_PIP  = 14; RING_DIP  = 15; RING_TIP   = 16
PINKY_MCP    = 17; PINKY_PIP = 18; PINKY_DIP = 19; PINKY_TIP  = 20

def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _finger_extended(lms, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    wrist = lms[WRIST]
    return _dist(lms[tip_idx], wrist) > _dist(lms[pip_idx], wrist)

def _thumb_extended(lms) -> bool:
    return _dist(lms[THUMB_TIP], lms[INDEX_MCP]) > _dist(lms[THUMB_IP], lms[INDEX_MCP])

class GestureRecognizer:
    PINCH_THRESHOLD_NORM = 0.07 

    def classify(self, hand: HandData) -> Gesture:
        lms = hand.pixel_landmarks
        if not lms:
            return Gesture.NONE

        index_up  = _finger_extended(lms, INDEX_TIP,  INDEX_PIP,  INDEX_MCP)
        middle_up = _finger_extended(lms, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
        ring_up   = _finger_extended(lms, RING_TIP,   RING_PIP,   RING_MCP)
        pinky_up  = _finger_extended(lms, PINKY_TIP,  PINKY_PIP,  PINKY_MCP)
        thumb_up  = _thumb_extended(lms)

        if self._is_pinching(hand):
            return Gesture.PINCH
        if index_up and middle_up and ring_up and pinky_up:
            return Gesture.PALM_OPEN
        if index_up and middle_up and not ring_up and not pinky_up:
            return Gesture.PEACE
        if thumb_up and not index_up and not middle_up and not ring_up and not pinky_up:
            if lms[THUMB_TIP][1] < lms[WRIST][1]:  
                return Gesture.THUMBS_UP
            else:
                return Gesture.THUMBS_DOWN
        return Gesture.NONE

    def get_pitch(self, hand: HandData) -> float:
        return float(hand.wrist_norm[0])

    def get_volume(self, hand: HandData) -> float:
        return float(1.0 - hand.wrist_norm[1])

    def _is_pinching(self, hand: HandData) -> bool:
        lms = hand.pixel_landmarks
        ref = _dist(lms[WRIST], lms[MIDDLE_MCP])
        if ref < 1e-6:
            return False
        return (_dist(lms[THUMB_TIP], lms[INDEX_TIP]) / ref) < self.PINCH_THRESHOLD_NORM * 10