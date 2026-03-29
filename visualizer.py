"""
visualizer.py
-------------
Renders the split-screen FingerFlow UI with Next-Gen Magical/Cyberpunk Visuals.
"""
from __future__ import annotations
from typing import List
import cv2
import numpy as np
from src.hand_tracker import HandData

# Upgraded Neon BGR Palettes for that "Magical" feel
INSTRUMENT_PALETTE: dict[str, dict] = {
    "Piano":        {"bg": (10,  15,  20),  "accent": (255, 200, 150), "glow": (255, 100, 50)},  # Ice Blue
    "Synth":        {"bg": (5,   20,  15),  "accent": (150, 255, 150), "glow": (50,  255, 100)}, # Neon Green
    "Bass":         {"bg": (20,  5,   10),  "accent": (100, 50,  255), "glow": (50,  50,  255)}, # Deep Red/Magenta
    "Ambient":      {"bg": (15,  15,  25),  "accent": (100, 200, 255), "glow": (50,  150, 255)}, # Ethereal Gold/Amber
    "Experimental": {"bg": (15,  5,   25),  "accent": (255, 150, 255), "glow": (255, 50,  200)}, # Cyberpunk Pink/Purple
}

STATE_COLORS = {
    "IDLE":        (120, 120, 120),
    "CALIBRATING": (255, 200, 80),
    "ACTIVE":      (80,  255, 120),
    "PLAYING":     (80,  120, 255),
}

FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD  = cv2.FONT_HERSHEY_DUPLEX

class Visualizer:
    def __init__(self, width: int = 1280, height: int = 480) -> None:
        self.width  = width
        self.height = height
        self.half_w = width // 2
        self._frame_counter = 0
        
        # Initialize an array of 80 floating particles [x, y]
        self.particles = np.random.rand(80, 2) * [self.half_w, self.height]
        self.particle_speeds = np.random.rand(80) * 2 + 1

    def render(self, cam_frame: np.ndarray, hand_data_list: List[HandData], state: str, instrument: str, volume: float, pitch: float, slide_idx: int = 0) -> np.ndarray:
        self._frame_counter += 1
        palette = INSTRUMENT_PALETTE.get(instrument, INSTRUMENT_PALETTE["Piano"])
        
        left  = self._build_left_panel(cam_frame, state, instrument, volume, pitch)
        right = self._build_right_panel(palette, state, instrument, volume, pitch, slide_idx)
        
        return np.hstack([left, right])

    def _build_left_panel(self, cam_frame: np.ndarray, state: str, instrument: str, volume: float, pitch: float) -> np.ndarray:
        panel = cv2.resize(cam_frame, (self.half_w, self.height))
        
        # Darkened HUD overlay bar at the top
        overlay = panel.copy()
        cv2.rectangle(overlay, (0, 0), (self.half_w, 60), (10, 10, 15), -1)
        cv2.addWeighted(overlay, 0.7, panel, 0.3, 0, panel)

        state_col = STATE_COLORS.get(state, (200, 200, 200))
        cv2.putText(panel, f"SYS.STATE: {state}", (15, 25), FONT_BOLD, 0.55, state_col, 1, cv2.LINE_AA)
        cv2.putText(panel, f"MODULE: {instrument}", (15, 50), FONT, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        # High-tech Volume & Pitch Bars
        bar_x, bar_y, bar_w, bar_h = self.half_w - 130, 12, 110, 10
        cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)
        cv2.rectangle(panel, (bar_x, bar_y), (bar_x + int(bar_w * volume), bar_y + bar_h), (80, 255, 120), -1)
        cv2.putText(panel, "AMP", (bar_x - 35, bar_y + 9), FONT, 0.35, (180, 180, 180), 1, cv2.LINE_AA)

        bar_y2 = bar_y + 22
        cv2.rectangle(panel, (bar_x, bar_y2), (bar_x + bar_w, bar_y2 + bar_h), (40, 40, 40), -1)
        cv2.rectangle(panel, (bar_x, bar_y2), (bar_x + int(bar_w * pitch), bar_y2 + bar_h), (255, 160, 80), -1)
        cv2.putText(panel, "FRQ", (bar_x - 35, bar_y2 + 9), FONT, 0.35, (180, 180, 180), 1, cv2.LINE_AA)

        # Futuristic Camera Corner Brackets
        c_len, thick = 30, 2
        col = (200, 200, 200)
        cv2.line(panel, (15, 75), (15 + c_len, 75), col, thick, cv2.LINE_AA)
        cv2.line(panel, (15, 75), (15, 75 + c_len), col, thick, cv2.LINE_AA)
        cv2.line(panel, (self.half_w - 15, self.height - 15), (self.half_w - 15 - c_len, self.height - 15), col, thick, cv2.LINE_AA)
        cv2.line(panel, (self.half_w - 15, self.height - 15), (self.half_w - 15, self.height - 15 - c_len), col, thick, cv2.LINE_AA)

        return panel

    def _build_right_panel(self, palette: dict, state: str, instrument: str, volume: float, pitch: float, slide_idx: int) -> np.ndarray:
        bg_col = palette["bg"]
        panel  = np.full((self.height, self.half_w, 3), bg_col, dtype=np.uint8)
        is_active = state in ("ACTIVE", "PLAYING")
        t = self._frame_counter

        # --- PARTICLE ENGINE (Stardust) ---
        # Particles float upwards. They move much faster when the volume is loud!
        speed_multiplier = 1.0 + (volume * 6.0 if is_active else 0.0)
        self.particles[:, 1] -= self.particle_speeds * speed_multiplier
        
        # Reset particles that float off the top
        reset_idx = self.particles[:, 1] < 0
        self.particles[reset_idx, 1] = self.height
        self.particles[reset_idx, 0] = np.random.rand(np.sum(reset_idx)) * self.half_w

        # Draw particles as tiny glowing dots
        for x, y in self.particles:
            cv2.circle(panel, (int(x), int(y)), 1, palette["glow"], -1, cv2.LINE_AA)

        # --- MAGICAL ENERGY BEAM (Waveform) ---
        n_points = self.half_w
        center_y = self.height // 2
        freq_vis = 2 + pitch * 5
        amp_vis  = int(volume * self.height * 0.35) if is_active else 10
        
        # Create 3 distinct threads of energy that intertwine
        pts_main, pts_fast, pts_slow = [], [], []
        for x in range(n_points):
            phase = (2 * np.pi * freq_vis * x / n_points)
            y_main = center_y + int(amp_vis * np.sin(phase + t * 0.15))
            y_fast = center_y + int((amp_vis * 0.6) * np.sin(phase * 1.5 - t * 0.25))
            y_slow = center_y + int((amp_vis * 0.3) * np.sin(phase * 2.0 + t * 0.1))
            pts_main.append([x, y_main])
            pts_fast.append([x, y_fast])
            pts_slow.append([x, y_slow])

        # Convert to numpy format for drawing
        arr_main = np.array(pts_main, np.int32).reshape((-1, 1, 2))
        arr_fast = np.array(pts_fast, np.int32).reshape((-1, 1, 2))
        arr_slow = np.array(pts_slow, np.int32).reshape((-1, 1, 2))

        # Draw outer Neon Glow (Thick, semi-transparent line)
        cv2.polylines(panel, [arr_main], False, palette["glow"], 15, cv2.LINE_AA)
        
        # Draw Solid Inner Cores
        cv2.polylines(panel, [arr_main], False, palette["accent"], 4, cv2.LINE_AA)
        cv2.polylines(panel, [arr_main], False, (255, 255, 255), 1, cv2.LINE_AA) # Hot white center
        cv2.polylines(panel, [arr_fast], False, palette["accent"], 2, cv2.LINE_AA) # Secondary thread
        cv2.polylines(panel, [arr_slow], False, palette["glow"], 1, cv2.LINE_AA)   # Tertiary thread

        # --- PULSING ENERGY CORE ---
        cx, cy = self.half_w // 2, self.height // 2
        pulse  = abs(np.sin(t * 0.1)) if is_active else 0.1
        radius = int(35 + volume * 70 * pulse)
        
        # Draw expanding aura rings
        for layer in range(4, 0, -1):
            alpha = layer / 4.0
            col = tuple(int(c * alpha) for c in palette["glow"])
            cv2.circle(panel, (cx, cy), radius + layer * 18, col, 2, cv2.LINE_AA)
            
        # Draw solid glowing center orb
        cv2.circle(panel, (cx, cy), radius, palette["accent"], -1, cv2.LINE_AA)
        cv2.circle(panel, (cx, cy), int(radius * 0.4), (255, 255, 255), -1, cv2.LINE_AA)

        # --- PROMINENT BRANDING ---
        title_text = "F I N G E R F L O W"
        (tw, _), _ = cv2.getTextSize(title_text, FONT_BOLD, 0.9, 2)
        # Text Glow Shadow
        cv2.putText(panel, title_text, ((self.half_w - tw) // 2, 50), FONT_BOLD, 0.9, palette["glow"], 4, cv2.LINE_AA)
        # White Text Core
        cv2.putText(panel, title_text, ((self.half_w - tw) // 2, 50), FONT_BOLD, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        # Instrument Subtitle
        inst_text = f"// {instrument.upper()} MODULE //"
        (iw, _), _ = cv2.getTextSize(inst_text, FONT, 0.5, 1)
        cv2.putText(panel, inst_text, ((self.half_w - iw) // 2, 85), FONT, 0.5, palette["accent"], 1, cv2.LINE_AA)

        # --- PRESENTATION SLIDES (HUD OVERLAY) ---
        if slide_idx > 0:
            overlay = panel.copy()
            cv2.rectangle(overlay, (0, 0), (self.half_w, self.height), (10, 10, 12), -1)
            cv2.addWeighted(overlay, 0.92, panel, 0.08, 0, panel) 
            
            title, lines = "", []
            if slide_idx == 1:
                title = "THE PROBLEM"
                lines = ["- Traditional instruments require years of practice.", "- Digital Audio Workstations (DAWs) use unintuitive mice.", "- Lack of free, highly expressive interfaces for creation."]
            elif slide_idx == 2:
                title = "OUR RESOLUTION"
                lines = ["- FingerFlow: An intuitive AI Air-Synthesizer.", "- Uses MediaPipe to track 21 hand landmarks in real-time.", "- Maps spatial hand coordinates directly to audio frequencies.", "- Zero-latency NumPy & Pygame engine."]
            elif slide_idx == 3:
                title = "TEAM CARPEDIEM"
                lines = ["- Priyansh Sinha (Team Lead & Backend)", "- Gaurav Tiwari (Frontend)", "- Anjali Singh (Database)", "- You (Computer Vision)"]
            
            cv2.putText(panel, title, (50, 160), FONT_BOLD, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(panel, (50, 180), (350, 180), palette["accent"], 2, cv2.LINE_AA)
            
            y_offset = 230
            for line in lines:
                cv2.putText(panel, line, (50, y_offset), FONT, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
                y_offset += 40
            cv2.putText(panel, "[ Press 0 to dismiss ]", (50, self.height - 40), FONT, 0.45, (100, 100, 100), 1, cv2.LINE_AA)

        return panel