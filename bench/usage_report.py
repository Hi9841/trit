"""Validate the paired Windows runs and print the measured tables for usage.md."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

SETS = {'clean': (200, 4009), 'other': (200, 3815), 'tech': (40, 473), 'tts16': (16, 386)}
LIMITS = {
    'cohere': {'cpu': [44, 94, 10, 4], 'gpu': [44, 94, 10, 4]},
    'unified': {'cpu': [56, 100, 18, 7], 'gpu': [54, 100, 18, 7]},
    'v3': {'cpu': [58, 124, 20, 5], 'gpu': [57, 125, 20, 5]},
    'v3-q8': {'cpu': [60, 128, 20, 5], 'gpu': [60, 128, 20, 5]},
}


def report(folder):
    identity = None
    binary = None
    latency, usage, quality, lengths = [], [], [], []
    for model, devices in LIMITS.items():
        texts = {}
        checkpoint = None
        for device, limits in devices.items():
            label = f'{model}-{device}'
            runs = [json.loads((folder / f'{label}-{part}.json').read_text(encoding='utf-8'))
                    for part in (1, 2, 'start-1', 'start-2', 'start-3')]
            warm, startup = runs[:2], runs[2:]
            rows = warm[0]['rows']
            texts[device] = [row['hyp'] for row in rows]
            checkpoint = checkpoint or warm[0]['model']
            first = next(row for row in rows if row['clip'] == 'tech/tech-01')
            for run in runs:
                binary = binary or run['dll_sha256']
                if (run['dll_sha256'] != binary or run['device'] != device or run['log']
                        or run['model'] != checkpoint or run.get('threads', 'auto') != 'auto'):
                    raise ValueError(f'{label}: inconsistent build, model, device, threads or log: {run["log"]}')
                if run['first_text'] != first['hyp'] or run['first_seconds'] != first['seconds']:
                    raise ValueError(f'{label}: first transcript changed')
            errors = []
            for name, (count, words) in SETS.items():
                subset = [row for row in rows if row['clip'].startswith(name + '/')]
                if len(subset) != count or sum(row['words'] for row in subset) != words:
                    raise ValueError(f'{label}: {name} incomplete')
                errors.append(sum(row['errors'] for row in subset))
            if any(total > limit for total, limit in zip(errors, limits)):
                raise ValueError(f'{label}: errors {errors} exceed budget {limits}')
            for run in warm:
                clips = [(row['clip'], row['seconds'], row['words']) for row in run['rows']]
                identity = identity or clips
                if clips != identity or len({clip[0] for clip in clips}) != 456:
                    raise ValueError(f'{label}: inconsistent clip set')
                if ([row['hyp'] for row in run['rows']] != texts[device]
                        or [row['errors'] for row in run['rows']] != [row['errors'] for row in rows]):
                    raise ValueError(f'{label}: repeat mismatch')
                if device == 'gpu' and max(run['gpu_s'].values(), default=0) <= 0:
                    raise ValueError(f'{label}: missing GPU activity')
            times = np.median([[row['ms'] for row in run['rows']] for run in warm], axis=0)
            duration = np.array([row['seconds'] for row in rows])
            percentiles = np.percentile(times, [50, 75, 95])
            load = median(run['load_ms'] for run in startup)
            first = median(run['first_ms'] for run in startup)
            total = median(run['load_ms'] + run['first_ms'] for run in startup)
            speed = duration.sum() * 1000 / times.sum()
            latency.append([label, *[f'{value:.1f}' for value in percentiles], f'{speed:.1f}',
                            round(load), round(first), round(total)])
            cores = median(run['cpu_s'] / run['wall_s'] for run in warm)
            gpu = median(max(run['gpu_s'].values(), default=0) / run['wall_s'] for run in warm)
            usage.append([label, f'{cores:.1f}', f'{cores / warm[0]["logical_cpus"]:.1%}',
                          f'{gpu:.1%}' if device == 'gpu' else '-',
                          round(median(run['rss_mib'] for run in warm)),
                          round(max(run['peak_mib'] for run in warm)),
                          round(max(run['vram_mib'][1] for run in warm)) if device == 'gpu' else '-'])
            changed = sum(left != right for left, right in zip(texts['cpu'], texts[device]))
            quality.append([label, *errors, sum(errors), f'{sum(errors) / 8683:.2%}',
                            changed if device == 'gpu' else '-'])
            bins = np.digitize(duration, [4, 8, 12])
            lengths.append([label, *[f'{np.median(times[bins == band]):.1f}' for band in range(4)]])
    for header, table in [('Model | p50 | p75 | p95 | x realtime | Load | First | Load + first', latency),
                          ('Model | CPU cores | CPU | GPU | RSS | Peak RSS | VRAM', usage),
                          ('Model | Clean | Other | Tech | TTS16 | Errors | WER | Text changes vs CPU', quality),
                          ('Model | <4 s | 4-8 s | 8-12 s | >=12 s', lengths)]:
        print(f'| {header} |')
        print('|---|' + '---:|' * header.count('|'))
        for row in table:
            print('| ' + ' | '.join(map(str, row)) + ' |')
        print()


if __name__ == '__main__':
    report(Path(sys.argv[1]))
