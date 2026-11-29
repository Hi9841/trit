"""Eight interleaved CLI blocks on one fixed corpus and a warm model."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


def run(binary, model, clips):
    command = [binary, 'transcribe', clips[0], *clips, '--model', model,
               '--device', 'gpu', '--language', 'en', '--format', 'json']
    process = subprocess.run(command, capture_output=True, encoding='utf-8', check=True,
                             env=dict(os.environ, TRIT_DEVICE='gpu'))
    if process.stderr.strip():
        raise RuntimeError(process.stderr)
    doc = json.loads(process.stdout)
    rows = doc['results']
    assert not doc['errors'] and [Path(row['file']).resolve() for row in rows] == [clips[0], *clips]
    assert all(row['text'].strip() and row['ms'] > 0 for row in rows)
    return rows[1:]


@contextmanager
def bench_lock():
    lock = Path(__file__).with_name('bench.lock')
    lock.touch(exist_ok=False)
    try:
        yield
    finally:
        lock.unlink()


def main():
    control, trial, model, output, *clips = [Path(arg).resolve() for arg in sys.argv[1:]]
    if not clips or output.exists():
        sys.exit('Need clips and a new output path')
    with bench_lock():
        pairs = []
        reference = None
        for block in range(8):
            pair = {}
            for side in ('ab' if block % 2 == 0 else 'ba'):
                rows = run(control if side == 'a' else trial, model, clips)
                texts = [row['text'] for row in rows]
                if reference is None:
                    reference = texts
                assert texts == reference, (block, side, texts, reference)
                pair[side] = [row['ms'] for row in rows]
            pairs.append(pair)
            output.write_text(json.dumps(dict(control=str(control), trial=str(trial), model=str(model),
                                              pairs=pairs, clips=list(map(str, clips)), texts=reference)), encoding='utf-8')
            print(block + 1, {side: round(statistics.median(times), 2) for side, times in pair.items()}, flush=True)
        ratios = [statistics.median(pair['b']) / statistics.median(pair['a']) for pair in pairs]
        positive = sum(ratio > 1 for ratio in ratios)
        nonzero = sum(ratio != 1 for ratio in ratios)
        tail = min(positive, nonzero - positive)
        probability = min(1, 2 * sum(math.comb(nonzero, count) for count in range(tail + 1)) / 2**nonzero)
        print('median B/A', statistics.median(ratios), 'median absolute paired change',
              statistics.median(abs(ratio - 1) for ratio in ratios), 'sign-test p', probability)


if __name__ == '__main__':
    main()
