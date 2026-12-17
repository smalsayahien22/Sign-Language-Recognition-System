"""Generates the short game sounds (src/game/web/sounds/*.wav) with numpy: soft sine tones with a slow attack and a smooth fade (quiet).
No third-party recordings are used, so there is nothing to license: the files are dedicated to the public domain (CC0).

  python scripts/make_sounds.py
"""
import wave
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src" / "game" / "web" / "sounds"
SR = 44100


def tone(freq, dur, vol=0.22, glide=None, decay=5.0, attack=0.025):
    """A soft sine note: a slow attack (no click) and a smooth fade, quiet (peak about 0.22 of full scale)."""
    t = np.arange(int(SR * dur)) / SR
    f = freq if glide is None else np.linspace(freq, glide, t.size)
    ph = 2 * np.pi * np.cumsum(np.broadcast_to(f, t.shape)) / SR
    w = np.sin(ph) + 0.12 * np.sin(2 * ph)                                   # a little of the 2nd harmonic: warm, not harsh
    env = np.minimum(1, t / attack) * np.exp(-decay * t / dur) * np.minimum(1, (dur - t) / 0.03)
    return vol * w * env / 1.12


def seq(*parts):
    return np.concatenate(parts)


def save(name, x):
    x = np.clip(x, -1, 1)
    with wave.open(str(OUT / name), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((x * 32767).astype("<i2").tobytes())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save("tick.wav", tone(523, 0.14, vol=0.3, decay=6))                                                  # countdown 3-2-1: one soft note
    save("start.wav", tone(659, 0.40, decay=4))                                                 # recording starts
    save("success.wav", seq(tone(523, 0.14), tone(659, 0.14), tone(784, 0.40, decay=4)))         # a small rising phrase
    save("heart_break.wav", seq(tone(392, 0.16, decay=4), tone(294, 0.45, decay=3.5)))          # two soft falling notes (no glide, no buzz)
    save("level_complete.wav", seq(*[tone(f, 0.16) for f in (523, 659, 784)], tone(1046, 0.6, decay=3.5)))
    save("stop.wav", tone(392, 0.32, decay=5))                                                   # recording ends


if __name__ == "__main__":
    main()
