"""Eight interleaved CLI blocks on one fixed corpus and a warm model."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


def run(binary, model, clips, env):
    command = [binary, 'transcribe', clips[0], *clips, '--model', model,
               '--device', 'gpu', '--language', 'en', '--format', 'json']
    process = subprocess.run(command, capture_output=True, encoding='utf-8', check=True, env=env)
    if process.stderr.strip():
        raise RuntimeError(process.stderr)
    doc = json.loads(process.stdout)
    rows = doc['results']
    assert not doc['errors'] and [Path(row['file']).resolve() for row in rows] == [clips[0], *clips]
    assert all(row['text'].strip() and row['ms'] > 0 for row in rows)
    return rows[1:]


def gpu_path(binary, env):
    try:
        process = subprocess.run([binary, 'doctor'], capture_output=True, encoding='utf-8',
                                 check=True, env=env, timeout=60)
    except subprocess.TimeoutExpired:
        sys.exit(f'{binary}: GPU probe timed out after 60 s')
    path = next((line[5:] for line in process.stdout.splitlines() if line.startswith('gpu: ')), '')
    if not path.endswith((', f16', ', f32')):
        sys.exit(f'{binary}: GPU unavailable: {path or "no gpu line"}')
    return path


@contextmanager
def bench_lock():
    lock = Path(__file__).with_name('bench.lock')
    lock.touch(exist_ok=False)
    try:
        yield
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('vulkan', 'dx12', 'metal'))
    for name in ('control', 'trial', 'model', 'output'):
        parser.add_argument(name, type=lambda arg: Path(arg).resolve())
    parser.add_argument('clips', type=lambda arg: Path(arg).resolve(), nargs='+')
    args = parser.parse_args()
    if args.output.exists():
        sys.exit('Need a new output path')
    env = dict(os.environ, TRIT_DEVICE='gpu')
    if args.backend:
        env['WGPU_BACKEND'] = args.backend
    with bench_lock():
        paths = [gpu_path(binary, env) for binary in (args.control, args.trial)]
        if paths[0] != paths[1] or (args.backend and f', {args.backend}, ' not in paths[0].lower()):
            sys.exit(f'GPU mismatch (requested {args.backend or "default"}): {paths}')
        print(f'GPU: {paths[0]}', flush=True)
        pairs = []
        reference = None
        for block in range(8):
            pair = {}
            for side in ('ab' if block % 2 == 0 else 'ba'):
                rows = run(args.control if side == 'a' else args.trial, args.model, args.clips, env)
                texts = [row['text'] for row in rows]
                if reference is None:
                    reference = texts
                assert texts == reference, (block, side, texts, reference)
                pair[side] = [row['ms'] for row in rows]
            pairs.append(pair)
            args.output.write_text(json.dumps(dict(control=str(args.control), trial=str(args.trial),
                                                   model=str(args.model), gpu=paths[0], pairs=pairs,
                                                   clips=list(map(str, args.clips)), texts=reference)),
                                   encoding='utf-8')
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
