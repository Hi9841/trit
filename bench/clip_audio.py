import wave
from pathlib import Path

import numpy as np


def read_clip(path: Path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2, path
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, w.getnchannels())
    samples = pcm.mean(axis=1).astype(np.float32) / 32767.0
    # The same cut as bench-asr: quiet after the last word down to 150 ms.
    frame, end = 160, len(samples)
    while end >= frame:
        power = float(np.mean(samples[end - frame:end] ** 2))
        if 10 * np.log10(power + 1e-12) >= -45.0:
            break
        end -= frame
    return samples[: min(end + 150 * 16, len(samples))]
