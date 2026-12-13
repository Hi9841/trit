"""One isolated Windows inference run. See bench/usage.md for the protocol."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import win32pdh as pdh
from whisper_normalizer.english import EnglishTextNormalizer

from clip_audio import read_clip
from words import edits

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / 'bench' / 'clips'
SETS = {'clean': 200, 'other': 200, 'tech': 40, 'tts16': 16}


class GpuCounters:
    def __init__(self):
        self.query = pdh.OpenQuery()
        self.running = pdh.AddEnglishCounter(self.query, r'\GPU Engine(*)\Running Time')
        self.memory = pdh.AddEnglishCounter(self.query, r'\GPU Process Memory(*)\Dedicated Usage')

    def snapshot(self):
        pdh.CollectQueryData(self.query)
        prefix = f'pid_{os.getpid()}_'

        def values(counter):
            items = pdh.GetFormattedCounterArray(counter, pdh.PDH_FMT_LARGE)
            return {key: value for key, value in items.items() if key.startswith(prefix)}

        return values(self.running), sum(values(self.memory).values()) / 2**20


def measure(model, device, startup_only, probe=False):
    os.environ['TRIT_DEVICE'] = device
    os.environ['TRIT_GPU_BACKEND'] = 'cuda'
    sys.path.insert(0, str(ROOT / 'bindings' / 'python'))
    import trit

    paths = []
    for name, count in SETS.items():
        clips = sorted((CLIPS / name).glob('*.wav'))
        if len(clips) != count:
            raise ValueError(f'{name}: expected {count} clips, found {len(clips)}')
        paths.extend(clips)
    messages = []
    trit.set_log(messages.append)
    process = psutil.Process()
    counters = GpuCounters() if device == 'gpu' and not (startup_only or probe) else None
    first = read_clip(CLIPS / 'tech' / 'tech-01.wav')
    start = time.perf_counter()
    engine = trit.Trit(model, device=device)
    loaded = time.perf_counter()
    if probe:
        if device != 'gpu' or 'CUDA' not in trit.gpu_info():
            raise ValueError('The position-table check requires CUDA')
        warmup = read_clip(paths[0])
        sample = read_clip(CLIPS / 'clean' / '1089-134686-0022.wav')
        for _ in range(2):
            engine.transcribe(warmup, language='en')
        texts = [engine.transcribe(sample, language='en') for _ in range(3)]
        if messages or not texts[0] or len(set(texts)) != 1:
            raise ValueError(f'Unexpected fallback or unstable replay: {messages}, {texts}')
        return texts[0]
    first_text = engine.transcribe(first, language='en')
    ready = time.perf_counter()
    result = dict(model=str(model), device=device, kind=engine.kind, log=messages,
                  threads=os.environ.get('TRIT_THREADS', 'auto'),
                  adapter=trit.gpu_info() if device == 'gpu' else None,
                  load_ms=(loaded - start) * 1000, first_ms=(ready - loaded) * 1000,
                  first_seconds=len(first) / 16000, first_text=first_text)
    if startup_only:
        return result
    before, initial_memory = counters.snapshot() if counters else ({}, 0)
    rows = []
    wall = time.perf_counter()
    cpu = time.process_time()
    for path in paths:
        samples = read_clip(path)
        begin = time.perf_counter()
        text = engine.transcribe(samples, language='en')
        elapsed = time.perf_counter() - begin
        rows.append(dict(clip=f'{path.parent.name}/{path.stem}', seconds=len(samples) / 16000,
                         ms=elapsed * 1000, hyp=text))
    cpu = time.process_time() - cpu
    wall = time.perf_counter() - wall
    memory = process.memory_info()
    after, final_memory = counters.snapshot() if counters else ({}, 0)
    if counters:
        pdh.CloseQuery(counters.query)
    busy = {key: (value - before.get(key, 0)) / 1e7 for key, value in after.items()}
    if counters and max(busy.values(), default=0) <= 0:
        raise RuntimeError('No measured GPU activity for this process')
    normalize = EnglishTextNormalizer()
    for path, row in zip(paths, rows):
        reference = normalize(path.with_suffix('.txt').read_text(encoding='utf-8-sig')).split()
        row['words'] = len(reference)
        row['errors'] = edits(reference, normalize(row['hyp']).split())
    result.update(wall_s=wall, cpu_s=cpu, logical_cpus=psutil.cpu_count(),
                  peak_mib=memory.peak_wset / 2**20, rss_mib=memory.rss / 2**20,
                  private_mib=memory.private / 2**20, gpu_s=busy,
                  vram_mib=[initial_memory, final_memory], rows=rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('device', choices=['cpu', 'gpu'])
    parser.add_argument('out', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--startup-only', action='store_true')
    modes.add_argument('--check-starts', type=int, metavar='N')
    modes.add_argument('--probe', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--dll', type=Path, default=ROOT / 'target/release/trit_ffi.dll')
    args = parser.parse_args()
    os.environ['TRIT_LIB'] = str(args.dll.resolve(strict=True))
    if args.check_starts is not None:
        if args.device != 'gpu' or args.check_starts < 2:
            parser.error('--check-starts requires gpu and at least two fresh processes')
        command = [sys.executable, __file__, str(args.model), args.device, str(args.out),
                   '--dll', str(args.dll), '--probe']
        texts = [json.loads(subprocess.check_output(command, timeout=60))
                 for _ in range(args.check_starts)]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(texts), encoding='utf-8')
        print(f'{len(set(texts))} distinct transcripts across {len(texts)} starts')
        if len(set(texts)) != 1:
            sys.exit('Cross-process transcript mismatch')
        return
    result = measure(args.model.resolve(strict=True), args.device, args.startup_only, args.probe)
    if args.probe:
        print(json.dumps(result))
        return
    result['dll_sha256'] = hashlib.sha256(args.dll.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result), encoding='utf-8')
    if args.startup_only:
        print(args.out.name, round(result['load_ms']), 'load ms,', round(result['first_ms']), 'first ms')
        return
    rows = result['rows']
    times = np.percentile([row['ms'] for row in rows], [50, 75, 95]).round(1)
    print(args.out.name, times, sum(row['errors'] for row in rows), 'errors',
          round(result['cpu_s'] / result['wall_s'], 2), 'cores',
          round(max(result['gpu_s'].values(), default=0) * 100 / result['wall_s'], 2),
          '% GPU', result['log'][:2])


if __name__ == '__main__':
    main()
