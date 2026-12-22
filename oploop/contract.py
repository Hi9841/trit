"""The contract lock: what every hot call returns, for good and bad input.

usage (from the repository root):
  uv run --no-project --python 3.12 --with numpy python oploop/contract.py record <trit_ffi library> [--only NAME,...]
  uv run --no-project --python 3.12 --with numpy python oploop/contract.py check <trit_ffi library> [--only NAME,...]

`record` runs once, on the released build, and does not overwrite a lock. `check` compares
each response with it byte for byte: alone, from a second engine, and with calls from
eight threads at the same time. A difference means that the change is wrong. The load test
(`tail.py`) checks the same texts under load.

TRIT_LOCK, TRIT_MODELS, and TRIT_CLIPS give another lock, models folder, and clips folder:
CI records a lock with the base of a pull request and checks its head.
"""

import ctypes
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path(os.environ.get("TRIT_LOCK", Path(__file__).with_name("contract.lock.json")))
MODELS = Path(os.environ.get("TRIT_MODELS", ROOT / "models"))
CLIPS = Path(os.environ.get("TRIT_CLIPS", ROOT / "bench" / "clips"))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bindings" / "python"))

SPEECH = {"redux": "parakeet-redux", "whisper": "whisper-tiny", "moonshine": "moonshine-tiny"}
SENTENCES = [
    line.split("|", 1)[1]
    for name in ("corpus.txt", "tech-corpus.txt")
    for line in (ROOT / "bench" / name).read_text(encoding="utf-8-sig").splitlines()
    if "|" in line
]
RAW = ["".join(c for c in s.lower() if c.isalnum() or c in " '") for s in SENTENCES]


def speech_clips():
    """Every fourth clip of the short sets, and two long recordings (they have joins)."""
    from clip_audio import read_clip

    paths = [p for s in ("clean", "other", "tech", "tts16") for p in sorted((CLIPS / s).glob("*.wav"))[::4]]
    paths += sorted((CLIPS / "long-clean").glob("*.wav"))[:2]
    return [(f"{p.parent.name}/{p.stem}", read_clip(p)) for p in paths]


class Raw:
    """The C ABI with no help from the binding: status, and body or error text."""

    def __init__(self, trit):
        self.trit, self.lib = trit, trit._lib

    def json(self, handle, samples, options, count=None):
        pointer, size, _keep = self.trit._samples(samples) if samples is not None else (None, 0, None)
        out = self.lib.trit_transcribe_json(handle, pointer, size if count is None else count, options)
        return self.answer(out)

    def answer(self, pointer):
        if not pointer:
            return ["error", self.lib.trit_last_error().decode()]
        try:
            return ["ok", ctypes.string_at(pointer).decode()]
        finally:
            self.lib.trit_free_text(pointer)


def digest(samples) -> str:
    return f"{len(samples)} samples {hashlib.sha256(bytes(samples)).hexdigest()}"


def bad_requests(raw, handle, clip):
    import numpy as np

    en = b'{"language":"en"}'
    nan, inf = clip.copy(), clip.copy()
    nan[1000:1100], inf[1000:1100] = np.nan, np.inf
    yield "no engine", raw.json(None, clip, en)
    yield "no samples, count 100", raw.json(handle, None, en, 100)
    yield "empty", raw.json(handle, clip[:0], en)
    yield "50 ms", raw.json(handle, clip[:800], en)
    yield "silence", raw.json(handle, np.zeros(32000, np.float32), en)
    yield "NaN", raw.json(handle, nan, en)
    yield "infinity", raw.json(handle, inf, en)
    yield "language xx", raw.json(handle, clip, b'{"language":"xx"}')
    yield "language 5", raw.json(handle, clip, b'{"language":5}')
    yield "unknown option", raw.json(handle, clip, b'{"speed":2}')
    yield "beam -1", raw.json(handle, clip, b'{"beam":-1}')
    yield "sample_rate 0", raw.json(handle, clip, b'{"sample_rate":0}')
    yield "not JSON", raw.json(handle, clip, b"{")
    yield "no file", raw.answer(raw.lib.trit_transcribe_wav_json(handle, b"no-such-file.wav", en))
    yield "good call after the errors", raw.json(handle, clip, en)


def responses(only, second: bool, threads: int):
    """(path, response) of every request."""
    import trit

    raw = Raw(trit)
    pool = ThreadPoolExecutor(threads)
    clips = speech_clips() if set(only) & set(SPEECH) else []
    for name in [n for n in SPEECH if n in only]:
        engines = [trit.Trit(MODELS / SPEECH[name]) for _ in range(1 + second)]
        handle = lambda i: engines[i % len(engines)]._live()
        ask = lambda job: (f"{name}/{job[1][0]}", raw.json(handle(job[0]), job[1][1], b'{"language":"en","timestamps":true}'))
        yield from pool.map(ask, enumerate(clips))
        for path, answer in bad_requests(raw, handle(0), clips[0][1]):
            yield f"{name}/bad/{path}", answer
    if "clean" in only:
        cleaner = trit.Cleaner(MODELS / "s1-mini")
        yield from pool.map(lambda j: (f"clean/{j[0]}", ["ok", cleaner.clean(j[1])]), enumerate(RAW[::4]))
        yield "clean/empty", ["ok", cleaner.clean("")]
        yield "clean/bad styling", raw.answer(raw.lib.trit_clean(cleaner._handle, b"hello", b"loud", None, None))
    if "speak" in only:
        voice = trit.Voice(MODELS / "kokoro-82m")
        yield from pool.map(lambda j: (f"speak/{j[0]}", ["ok", digest(voice.speak(j[1]))]), enumerate(SENTENCES[::8]))
        yield "speak/bf_emma", ["ok", digest(voice.speak(SENTENCES[0], voice="bf_emma", speed=1.1))]
        try:
            yield "speak/bad voice", ["ok", digest(voice.speak("hello", voice="nobody"))]
        except trit.TritError as error:
            yield "speak/bad voice", ["error", str(error)]


def dictionary_race(name) -> bool:
    """Whether three calls on long recordings end while the dictionary changes. A call that
    waits for another with the dictionary locked would hang."""
    import trit
    from clip_audio import read_clip

    engine = trit.Trit(MODELS / SPEECH[name])
    clips = [read_clip(p) for p in sorted((CLIPS / "long-clean").glob("*.wav"))[:3]]
    # Daemons: a hang must fail the check, not hold it.
    calls = [Thread(target=lambda c=c: [engine.transcribe(c, language="en") for _ in range(3)], daemon=True) for c in clips]
    changes = Thread(target=lambda: [(engine.set_dictionary([]), time.sleep(0.005)) for _ in range(300)], daemon=True)
    for thread in (*calls, changes):
        thread.start()
    end = time.monotonic() + 30
    for thread in (*calls, changes):
        thread.join(max(0.0, end - time.monotonic()))
    return not any(t.is_alive() for t in (*calls, changes))


def cancel_while_waiting() -> float:
    """The ms from `cancel` to the end of a call that waits behind three long ones."""
    import trit
    from clip_audio import read_clip

    clip = read_clip(sorted((CLIPS / "long-clean").glob("*.wav"))[0])
    busy, waiting = (trit.Trit(MODELS / SPEECH["redux"]) for _ in range(2))
    ended = []

    def call():
        try:
            waiting.transcribe(clip, language="en")
        except trit.TritError:
            ended.append(time.perf_counter())

    others = [Thread(target=busy.transcribe, args=(clip, "en")) for _ in range(3)]
    for thread in others:
        thread.start()
    time.sleep(0.03)
    last = Thread(target=call)
    last.start()
    time.sleep(0.03)
    start = time.perf_counter()
    stopped = waiting.cancel()
    for thread in (last, *others):
        thread.join()
    return (ended[0] - start) * 1000 if stopped and ended else float("inf")


def plain(answer):
    """Error texts name the model folder, which depends on the computer."""
    return [answer[0], answer[1].replace(str(MODELS), "<models>").replace("\\", "/")]


def main() -> None:
    verb, library = sys.argv[1:3]
    os.environ["TRIT_LIB"] = str(Path(library).resolve())
    names = [*SPEECH, "clean", "speak"]
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else names
    if verb == "record":
        if LOCK.exists():
            sys.exit(f"{LOCK} exists: a failed check means that the change is wrong, not the lock")
        got = {path: plain(answer) for path, answer in responses(only, False, 1)}
        LOCK.write_text(json.dumps(got, indent=0, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"recorded {len(got)} responses")
        return
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    wrong = 0
    for label, second, threads in (("one at a time", False, 1), ("two engines, eight threads", True, 8)):
        seen = 0
        for path, answer in responses(only, second, threads):
            seen += 1
            if lock.get(path) != plain(answer):
                wrong += 1
                print(f"DIFFERENT {path}\n  lock {lock.get(path)}\n  now  {plain(answer)}")
        expected = sum(path.split("/")[0] in only for path in lock)
        if seen != expected:
            wrong += 1
            print(f"{seen} responses, {expected} in the lock")
        print(f"{label}: {seen} responses, {wrong} wrong")
    for name in [n for n in SPEECH if n in only and sorted((CLIPS / "long-clean").glob("*.wav"))]:
        if dictionary_race(name):
            print(f"{name}: calls end while the dictionary changes")
        else:
            wrong += 1
            print(f"{name}: HANGS while the dictionary changes", flush=True)
            os._exit(1)
        if name == "redux":
            ms = cancel_while_waiting()
            # The header promises a part of a second.
            wrong += ms > 250
            print(f"redux: a call that waits ends {ms:.0f} ms after its cancel")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
