"""Prepare the short English suite for examples/batch_bench.rs.

Run from the repository root with the same numpy environment as comparison.py.
Pass an output directory and pipe stdout to the example's stdin.
"""

import struct
import sys
import wave
from pathlib import Path

from clip_audio import read_clip


def frames(path):
    with wave.open(str(path)) as wav:
        return wav.getnframes()


def prepare(root, output):
    paths = sorted(path for group in ("clean", "other", "tech") for path in (root / group).glob("*.wav"))
    if not paths:
        raise SystemExit("No English benchmark clips found")
    for path in sorted(paths, key=frames):
        # Preserve the normalized float samples and benchmark silence cut.
        data = read_clip(path).astype("<f4").tobytes()
        target = output / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        header = struct.pack(
            "<4sI8sIHHIIHH4sI", b"RIFF", 36 + len(data), b"WAVEfmt ", 16,
            3, 1, 16000, 64000, 4, 32, b"data", len(data),
        )
        target.write_bytes(header + data)
        print(target)


if __name__ == "__main__":
    prepare(Path("bench/clips"), Path(sys.argv[1]))
