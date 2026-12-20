"""One WAV per word (151) for the "انطق" button of the free translation, for devices WITHOUT an Arabic voice in the browser / window.

  python scripts/make_word_audio.py            # -> src/game/web/words_audio/<id>.wav  (Windows only: the Arabic voice "Microsoft Naayf" of the system)

The page speaks with speechSynthesis (an Arabic voice of the device) when there is one and plays these files one after the other when there is not.
The text of every word is its Arabic name without the second name in brackets (sentences.clean). The silence at the start and the end of each file is cut
so that the words follow each other without long gaps. Needs Windows 10/11 with an Arabic voice installed (Settings > Time & language > Speech).
"""
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from game import sentences  # noqa: E402

OUT = ROOT / "src" / "game" / "web" / "words_audio"


def trim(path, thresh=0.01, keep=0.05):
    """Cut the silence at both ends (keep 50 ms)."""
    with wave.open(str(path)) as w:
        params, raw = w.getparams(), w.readframes(w.getnframes())
    x = np.frombuffer(raw, np.int16)
    loud = np.flatnonzero(np.abs(x) > thresh * 32768)
    if len(loud) == 0:
        return len(x) / params.framerate
    pad = int(keep * params.framerate)
    y = x[max(0, loud[0] - pad):min(len(x), loud[-1] + pad)]
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        w.writeframes(y.astype(np.int16).tobytes())
    return len(y) / params.framerate


def main():
    names = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        j = Path(d) / "words.json"
        j.write_text(json.dumps({k: sentences.clean(v[0]) for k, v in names.items()}, ensure_ascii=False), encoding="utf-8")
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "make_word_audio.ps1"), "-Json", str(j), "-OutDir", str(OUT)],
                           capture_output=True, text=True, encoding="utf-8")
    print(r.stdout.strip(), r.stderr.strip()[-300:])
    if r.returncode:
        sys.exit("no Arabic voice or the synthesis failed")
    secs = [trim(OUT / f"{k}.wav") for k in names]
    print(f"{len(secs)} files, {sum(f.stat().st_size for f in OUT.glob('*.wav')) / 1e6:.1f} MB, {np.mean(secs):.2f} s per word on average")


if __name__ == "__main__":
    main()
