"""
main.py
-------
FingerFlow entry point — state machine + main loop + Live Pitch Deck.
"""
from __future__ import annotations
import sys
from enum import Enum, auto
import cv2
import pygame
from src.hand_tracker import HandTracker
from src.gesture_recognizer import GestureRecognizer, Gesture
from src.audio_engine import AudioEngine
from src.visualizer import Visualizer

class State(Enum):
    IDLE        = auto()
    CALIBRATING = auto()
    ACTIVE      = auto()
    PLAYING     = auto()

class GestureDebouncer:
    def __init__(self, hold_frames: int = 8) -> None:
        self._hold = hold_frames
        self._last: Gesture = Gesture.NONE
        self._count: int = 0

    def update(self, gesture: Gesture) -> Gesture:
        if gesture == self._last:
            self._count += 1
            if self._count == self._hold:
                return gesture 
        else:
            self._last  = gesture
            self._count = 1
        return Gesture.NONE

class FingerFlowApp:
    WINDOW_TITLE  = "FingerFlow"  # Removed emoji to prevent Windows crash
    CAM_WIDTH     = 640
    CAM_HEIGHT    = 480
    DISPLAY_WIDTH = 1280

    def __init__(self, cam_index: int = 0) -> None:
        self._tracker    = HandTracker(max_hands=2)
        self._recognizer = GestureRecognizer()
        self._audio      = AudioEngine()
        self._visualizer = Visualizer(self.DISPLAY_WIDTH, self.CAM_HEIGHT)
        self._debouncer  = GestureDebouncer(hold_frames=8)

        self._state      = State.IDLE
        self._volume     = 0.5
        self._pitch      = 0.5

        self._cap = cv2.VideoCapture(cam_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.CAM_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.CAM_HEIGHT)
        if not self._cap.isOpened():
            print("[ERROR] Could not open webcam.")
            sys.exit(1)

        pygame.init()

    def run(self) -> None:
        print("[INFO] FingerFlow started. Press Q to quit.")
        print("[INFO] Show Peace Sign to begin calibration.")
        print("[INFO] Presentation Controls: Press 1, 2, 3 for slides. Press 0 to hide.")

        slide_idx = 0  # Keeps track of the active presentation slide

        while True:
            ret, frame = self._cap.read()
            if not ret: continue

            frame = cv2.flip(frame, 1)
            hands = self._tracker.process(frame)

            for hand in hands:
                self._tracker.draw_landmarks(frame, hand)

            raw_gesture = self._recognizer.classify(hands[0]) if hands else Gesture.NONE
            stable_gesture = self._debouncer.update(raw_gesture)
            self._handle_gesture(stable_gesture, hands)

            if hands and self._state in (State.ACTIVE, State.PLAYING):
                self._volume = self._recognizer.get_volume(hands[0])
                self._pitch  = self._recognizer.get_pitch(hands[0])
                if self._state == State.PLAYING:
                    self._audio.set_volume(self._volume)
                    self._audio.set_pitch(self._pitch)

            # Render the UI with the pitch deck overlay
            composite = self._visualizer.render(
                frame, hands, self._state.name, self._audio.instrument, self._volume, self._pitch, slide_idx
            )
            cv2.imshow(self.WINDOW_TITLE, composite)

            # Keyboard controls for the Pitch Deck & Quitting
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27): 
                break
            elif key == ord('0'): slide_idx = 0
            elif key == ord('1'): slide_idx = 1
            elif key == ord('2'): slide_idx = 2
            elif key == ord('3'): slide_idx = 3

        self._shutdown()

    def _handle_gesture(self, gesture: Gesture, hands) -> None:
        if gesture == Gesture.NONE: return

        if self._state == State.IDLE and gesture == Gesture.PEACE:
            self._state = State.CALIBRATING
        elif self._state == State.CALIBRATING and gesture == Gesture.PALM_OPEN:
            self._state = State.ACTIVE
        elif self._state == State.ACTIVE:
            if gesture == Gesture.PINCH:
                self._state = State.PLAYING
                self._audio.play(self._pitch, self._volume)
            elif gesture == Gesture.THUMBS_UP: self._audio.next_instrument()
            elif gesture == Gesture.THUMBS_DOWN: self._audio.prev_instrument()
        elif self._state == State.PLAYING:
            if gesture == Gesture.PINCH:
                self._state = State.ACTIVE
                self._audio.stop()
            elif gesture == Gesture.THUMBS_UP: self._audio.next_instrument()
            elif gesture == Gesture.THUMBS_DOWN: self._audio.prev_instrument()

    def _shutdown(self) -> None:
        self._audio.close()
        self._tracker.close()
        self._cap.release()
        cv2.destroyAllWindows()
        pygame.quit()

# THIS is the magic block that was missing! It tells Python to actually start the app.
if __name__ == "__main__":
    app = FingerFlowApp()
    app.run()