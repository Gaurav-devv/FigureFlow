"""
audio_engine.py
---------------
Generates and plays synthesised waveforms via Pygame's audio mixer.
Supports 5 instruments with real-time pitch and volume control.
"""
from __future__ import annotations

import math
import threading
from typing import Optional

import numpy as np
import pygame

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SAMPLE_RATE  = 44_100      # Hz
BUFFER_SIZE  = 512
CHANNELS     = 1
SAMPLE_WIDTH = -16         # 16-bit signed

MIN_FREQ = 130.81
MAX_FREQ = 1046.5

INSTRUMENTS = ["Piano", "Synth", "Bass", "Ambient", "Experimental"]

# ---------------------------------------------------------------------------
# Waveform generators
# ---------------------------------------------------------------------------
def _freq_from_norm(pitch_norm: float) -> float:
    return MIN_FREQ * (MAX_FREQ / MIN_FREQ) ** float(np.clip(pitch_norm, 0.0, 1.0))

def _make_sine(freq: float, duration: float = 1.0, amplitude: float = 0.5) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    return (amplitude * np.sin(2 * math.pi * freq * t)).astype(np.float32)

def _make_sawtooth(freq: float, duration: float = 1.0, amplitude: float = 0.4) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    wave = np.zeros_like(t)
    for k in range(1, 9):
        wave += ((-1) ** (k + 1)) / k * np.sin(2 * math.pi * k * freq * t)
    wave = wave * (2 / math.pi)
    return (amplitude * wave).astype(np.float32)

def _make_bass(freq: float, duration: float = 1.0, amplitude: float = 0.6) -> np.ndarray:
    bass_freq = min(freq, 200.0)
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    return (amplitude * np.sin(2 * math.pi * bass_freq * t)).astype(np.float32)

def _make_ambient(freq: float, duration: float = 2.0, amplitude: float = 0.35) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    wave = (np.sin(2 * math.pi * freq * t) + 0.5 * np.sin(2 * math.pi * freq * 1.005 * t))
    envelope = np.exp(-t * 0.5)
    return (amplitude * wave * envelope).astype(np.float32)

def _make_experimental(freq: float, duration: float = 1.0, amplitude: float = 0.45) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    mod_index = 3.0
    mod_freq  = freq * 2.1
    modulator = mod_index * np.sin(2 * math.pi * mod_freq * t)
    carrier   = np.sin(2 * math.pi * freq * t + modulator)
    return (amplitude * carrier).astype(np.float32)

_GENERATORS = {
    "Piano":        _make_sine,
    "Synth":        _make_sawtooth,
    "Bass":         _make_bass,
    "Ambient":      _make_ambient,
    "Experimental": _make_experimental,
}

def _to_pygame_sound(wave: np.ndarray, volume: float) -> pygame.mixer.Sound:
    wave = np.clip(wave * volume, -1.0, 1.0)
    pcm  = (wave * 32767).astype(np.int16)
    return pygame.mixer.Sound(buffer=pcm.tobytes())

# ---------------------------------------------------------------------------
# AudioEngine
# ---------------------------------------------------------------------------
class AudioEngine:
    def __init__(self) -> None:
        pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=SAMPLE_WIDTH, channels=CHANNELS, buffer=BUFFER_SIZE)
        pygame.mixer.init()
        self._instrument_idx: int = 0
        self._current_sound: Optional[pygame.mixer.Sound] = None
        self._channel: Optional[pygame.mixer.Channel] = None
        self._playing: bool = False
        self._pitch_norm: float = 0.5
        self._volume_norm: float = 0.7
        self._lock = threading.Lock()

    @property
    def instrument(self) -> str:
        return INSTRUMENTS[self._instrument_idx]

    def next_instrument(self) -> str:
        self._instrument_idx = (self._instrument_idx + 1) % len(INSTRUMENTS)
        if self._playing:
            self._restart()
        return self.instrument

    def prev_instrument(self) -> str:
        self._instrument_idx = (self._instrument_idx - 1) % len(INSTRUMENTS)
        if self._playing:
            self._restart()
        return self.instrument

    def play(self, pitch_norm: float = 0.5, volume_norm: float = 0.7) -> None:
        with self._lock:
            self._pitch_norm  = float(np.clip(pitch_norm,  0.0, 1.0))
            self._volume_norm = float(np.clip(volume_norm, 0.05, 1.0))
            self._start_sound()
            self._playing = True

    def stop(self, fade_ms: int = 100) -> None:
        with self._lock:
            if self._channel and self._channel.get_busy():
                self._channel.fadeout(fade_ms)
            self._playing = False

    def set_pitch(self, pitch_norm: float) -> None:
        pitch_norm = float(np.clip(pitch_norm, 0.0, 1.0))
        if abs(pitch_norm - self._pitch_norm) > 0.01 and self._playing:
            with self._lock:
                self._pitch_norm = pitch_norm
                self._restart()

    def set_volume(self, volume_norm: float) -> None:
        volume_norm = float(np.clip(volume_norm, 0.05, 1.0))
        with self._lock:
            self._volume_norm = volume_norm
            if self._channel:
                self._channel.set_volume(volume_norm)

    @property
    def is_playing(self) -> bool:
        return self._playing

    def _build_wave(self) -> np.ndarray:
        freq = _freq_from_norm(self._pitch_norm)
        gen  = _GENERATORS[self.instrument]
        return gen(freq)

    def _start_sound(self) -> None:
        wave  = self._build_wave()
        sound = _to_pygame_sound(wave, self._volume_norm)
        if self._channel is None:
            self._channel = pygame.mixer.find_channel(force=True)
        if self._channel.get_busy():
            self._channel.stop()
        self._channel.play(sound, loops=-1)
        self._current_sound = sound

    def _restart(self) -> None:
        self._start_sound()

    def close(self) -> None:
        self.stop(fade_ms=0)
        pygame.mixer.quit()