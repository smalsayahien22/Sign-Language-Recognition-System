"""Generates the short game sounds (src/game/web/sounds/*.wav) with numpy: sine/triangle tones with an envelope.
No third-party recordings are used, so there is nothing to license: the files are dedicated to the public domain (CC0).

  python scripts/make_sounds.py
"""
import wave
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src" / "game" / "web" / "sounds"
SR = 44100


def tone(freq, dur, vol=0.5, kind="sine", glide=None, decay=6.0):
    t = np.arange(int(SR * dur)) / SR
    f = freq if glide is None else np.linspace(freq, glide, t.size)
    ph = 2 * np.pi * np.cumsum(np.broadcast_to(f, t.shape)) / SR
    w = np.sin(ph) if kind == "sine" else (2 / np.pi) * np.arcsin(np.sin(ph))
    env = np.minimum(1, t / 0.008) * np.exp(-decay * t / dur)
    return vol * w * env


def seq(*parts):
    return np.concatenate(parts)


def save(name, x):
    x = np.clip(x, -1, 1)
    with wave.open(str(OUT / name), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((x * 32767).astype("<i2").tobytes())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save("tick.wav", tone(660, 0.12, 0.5, "triangle", decay=5))                                  # countdown 3-2-1
    save("start.wav", tone(1046, 0.35, 0.5, "sine", decay=4))                                    # recording starts
    save("success.wav", seq(tone(523, 0.11, 0.5, "triangle"), tone(659, 0.11, 0.5, "triangle"), tone(784, 0.28, 0.5, "triangle", decay=4)))
    save("heart_break.wav", seq(tone(330, 0.12, 0.5, "triangle", decay=3), tone(220, 0.30, 0.5, "triangle", glide=140, decay=4)))
    save("level_complete.wav", seq(*[tone(f, 0.13, 0.5, "triangle") for f in (523, 659, 784)], tone(1046, 0.5, 0.5, "triangle", decay=3)))
    save("stop.wav", tone(440, 0.3, 0.45, "sine", decay=5))                                       # recording ends


if __name__ == "__main__":
    main()
