"""The recordings of the `files` test: every eighth of the 456 clips as WAV files at 48 and 44.1 kHz, as a microphone
gives them, with their silence. usage: python bench/arena_clips.py (needs soxr; in the folder of the arena's packages)"""
import sys
import wave

import numpy as np

from arena import SHORT, clips_of
from arena_engines import MORE, read_wav

sys.path.append(str(MORE / "envs/extra"))
import soxr  # noqa: E402

for rate in (48000, 44100):
    out, seconds = MORE / "clips" / str(rate), 0.0
    out.mkdir(parents=True, exist_ok=True)
    for path in clips_of(SHORT)[::8]:
        samples, at = read_wav(path)
        up = np.clip(soxr.resample(samples, at, rate, "VHQ"), -1, 1)
        with wave.open(str(out / path.name), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(np.rint(up * 32767).astype(np.int16).tobytes())
        (out / path.name).with_suffix(".txt").write_text(path.with_suffix(".txt").read_text(encoding="utf-8-sig"), encoding="utf8")
        seconds += len(up) / rate
    print(f"{rate} Hz: {len(list(out.glob('*.wav')))} files, {seconds:.0f} s")
