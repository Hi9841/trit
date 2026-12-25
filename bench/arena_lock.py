"""bench/benchmark.lock.json: everything that goes into the benchmark, with its SHA-256 (rules D1, D2, D8 of
docs/benchmark-methodology.md). `python bench/arena.py lock` writes it once, with the support matrix that says which
engine runs which model. `check` runs before each session and stops it when one byte differs, `check_all` before the
first one. A model file has the Hugging Face repository and revision that hold the same bytes."""
import base64
import csv
import ctypes
import hashlib
import json
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from arena import BENCH, SHORT, WARM, clips_of, counted
from arena_engines import CORES, FILES, MORE, ROOT
from arena_matrix import CELLS, ENGINES, MODELS, Cell

LOCK, SPEEDS = BENCH / "benchmark.lock.json", BENCH / "arena_speeds.json"
FREE_GB = 20  # the texts and logs are small; a new build of Trit may write new weight caches of some GB
PYTHONS = {"base": FILES / "env", **{n: MORE / f"envs/{n}" for n in ("torch", "ort", "whisperx", "sherpa")}}
HARNESS = ["arena.py", "arena_engines.py", "arena_matrix.py", "arena_measure.py", "arena_plan.py", "arena_lock.py", "arena_whisper.cpp", "clip_audio.py", "../bindings/python/trit.py"]
# Where the model files come from. The lock keeps the one whose bytes are the same.
REPOSITORIES = """handy-computer/parakeet-tdt-0.6b-v3-gguf handy-computer/parakeet-unified-en-0.6b-gguf handy-computer/cohere-transcribe-2.0-gguf
handy-computer/cohere-transcribe-2.0-nano-gguf handy-computer/whisper-large-v3-turbo-gguf handy-computer/moonshine-base-gguf ggerganov/whisper.cpp
ggml-org/parakeet-GGUF mobiuslabsgmbh/faster-whisper-large-v3-turbo openai/whisper-large-v3-turbo nvidia/parakeet-tdt-0.6b-v3 nvidia/parakeet-unified-en-0.6b
CohereLabs/cohere-transcribe-2.0 CohereLabs/cohere-transcribe-2.0-nano moonshine-ai/moonshine-base mudler/parakeet-cpp-gguf audio-cpp/audio.cpp-gguf
csukuangfj/sherpa-onnx-whisper-turbo csukuangfj/sherpa-onnx-moonshine-base-en-int8 csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8
csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8
sakurasui/cohere-transcribe-2.0-sherpa-onnx-int8 sakurasui/cohere-transcribe-2.0-nano-sherpa-onnx-int8 istupakov/parakeet-tdt-0.6b-v3-onnx onnx-community/whisper-large-v3-turbo zzssxxcc/parakeet-unified-en-0.6b-onnx""".split()
MADE = {"nemo-speech-unified-q8_0.gguf": "convert_model.py of NeMo-Speech.cpp 0.4.0, from the .nemo file of nvidia/parakeet-unified-en-0.6b",
        "parakeet.cpp-unified-q8_0.gguf": "convert_parakeet_to_gguf.py of parakeet.cpp 0.6.1, --dtype q8_0, from the same file"}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hashes(paths):
    paths = sorted(set(paths))
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(paths, pool.map(sha256, paths)))


def name(path):
    """A path that is the same on another computer: from the checkout, the folder of the arena, or the Hugging Face cache."""
    for root, short in ((MORE, "arena"), (ROOT, "trit"), (Path.home(), "home")):
        if path.is_relative_to(root):
            return f"{short}/{path.relative_to(root).as_posix()}"
    return path.as_posix()


def clip_files():
    """The clips with their references, and the recordings of the microphone test."""
    wavs = [*clips_of(SHORT), *clips_of(["very-long/05-minutes", "long-clean/1089-134686-0000-7"]), WARM, *clips_of(["48000", "44100"], root=MORE / "clips")]
    return [f for w in wavs for f in (w, w.with_suffix(".txt"))]


def model_files(engine, model):
    """The files that an engine reads for a model: weights, and what lies next to them. Not Trit's own cache."""
    from arena_measure import files_of
    file = CELLS[engine, model].file
    folder = file if file.is_dir() else file.parent
    near = [p for p in folder.glob("*") if p.suffix in (".json", ".txt", ".jinja", ".data", ".model") and p.is_file()] if folder != FILES else []
    both = []
    if engine == "onnx-asr":  # another export for the GPU
        both = files_of({"parakeet-v3": MORE / "models/v3-onnx-fp16", "whisper-turbo": MORE / "models/onnx/whisper-turbo-fp16"}.get(model, folder))
    own = lambda p: set(p.relative_to(folder).parts) if p.is_relative_to(folder) else set()
    return [p for p in {*files_of(file), *near, *both} if not own(p) & {".cache", ".trit", "test_wavs"}]


def engine_files(engine):
    """What runs: the libraries of a native engine, and for a Python package its RECORD, which has the hash of each file."""
    packages = lambda env, *names: [p for n in names for p in (env / "Lib/site-packages").glob(f"{n}-*.dist-info/RECORD")]
    base, env = FILES / "env", MORE / "envs"
    dll = lambda *folders: [p for f in folders for p in f.rglob("*.dll")]
    return {"trit": lambda: [],  # `write` gets it by name
            "transcribe.cpp": lambda: [*dll(FILES / "cohere/tcpp/cpu", FILES / "cohere/tcpp/cuda"), FILES / "cohere/tcpp/py/transcribe_cpp/__init__.py"],
            "whisper.cpp": lambda: dll(FILES / "wbuild/bin/Release", MORE / "dl/whispercpp-cuda/x"),
            "faster-whisper": lambda: packages(base, "faster_whisper", "ctranslate2"),
            "whisperx": lambda: packages(env / "whisperx", "whisperx", "faster_whisper", "ctranslate2", "torch"),
            "transformers": lambda: packages(env / "torch", "transformers", "torch"),
            "nemo": lambda: packages(env / "torch", "nemo_toolkit", "torch"),
            "nemo-speech.cpp": lambda: dll(MORE / "dl/nemo-speech-cpu/x", MORE / "dl/nemo-speech-cuda/x"),
            "parakeet.cpp": lambda: [FILES / "pbuild/Release/parakeet.dll", *dll(MORE / "dl/parakeetcpp-cuda/x")],
            "audio.cpp": lambda: dll(FILES / "alib/libs", FILES / "acuda/libs"),
            "sherpa-onnx": lambda: packages(base, "sherpa_onnx") + packages(env / "sherpa", "sherpa_onnx"),
            "onnx-asr": lambda: packages(env / "ort", "onnx_asr", "onnxruntime_gpu"),
            "wavo": lambda: [*(MORE / "dl/wavo/x").rglob("wavo.exe")]}[engine]()


def settings():
    import arena_plan as p
    return {"rounds": p.ROUNDS, "rest_s": p.REST, "quiet_percent": p.QUIET, "threads": [*p.THREADS, p.CORES], "callers": [1, *p.CALLERS], "batch": 32,
            "language": "en", "beams": "1 and 5", "control": p.CONTROL, "spread": p.SPREAD,
            "parts": p.PARTS, "one_process": p.IN_ONE, "sets_rule": " ".join(p.sets.__doc__.split())}


def plan_sets():
    import arena_plan
    return arena_plan.sets()


def tried(engine, model):
    return isinstance(CELLS[engine, model], Cell)


def shared_files():
    """What several engines use: the CUDA 12 libraries, the detectors of silence, and the resampler."""
    home = Path.home() / ".cache"
    silero = [p for folder in (home / "torch/hub", home / "huggingface/hub") for d in folder.glob("*silero*") for p in d.rglob("*")
              if p.suffix in (".onnx", ".jit", ".safetensors")]
    return [p for p in {*(FILES / "cuda/nvidia").rglob("*.dll"), *(MORE / "models/silero").glob("*.*"), *(MORE / "envs/extra").rglob("*.pyd"), *silero} if p.is_file()]


def packages():
    """Every package of every Python environment, with its version."""
    return {n: sorted(p.name.removesuffix(".dist-info") for p in (root / "Lib/site-packages").glob("*.dist-info")) for n, root in PYTHONS.items()}


def write(out, trit, commit):
    from importlib.metadata import version
    begun, support = time.time(), json.loads((out / "support.json").read_text(encoding="utf8"))
    models = {f"{e}/{m}": model_files(e, m) for e in ENGINES for m in MODELS if tried(e, m)}
    engines = {e: [trit.resolve()] if e == "trit" else engine_files(e) for e in ENGINES} | {"shared": shared_files()}
    empty = [k for k, v in {**models, **engines}.items() if not v] + [f"{e}/{m}/{d}" for e in ENGINES for m in MODELS for d in ("cpu", "cuda")
                                                                    if f"{e}/{m}/{d}" not in support]
    if empty:
        raise SystemExit("no files, or no state in support.json: " + ", ".join(empty))
    known = hashes([p for ps in (*models.values(), *engines.values()) for p in ps])
    origin = origins()
    entry = lambda p: {"file": name(p), "sha256": known[p], "bytes": p.stat().st_size} | (
        {"from": origin[known[p]]} if known[p] in origin else {"made": MADE[p.name]} if p.name in MADE else {})
    keep = ("state", "why", "source", "version", "settings")
    lock = {"made": time.strftime("%Y-%m-%d"), "trit_commit": commit, "settings": settings(), "sets": plan_sets(), "scorer": f"whisper-normalizer {version('whisper-normalizer')}",
            "packages": packages(), "harness": {f: sha256(BENCH / f) for f in HARNESS},
            "engines": {e: {"version": next((v["version"] for k, v in support.items() if k.startswith(f"{e}/") and v.get("version")), ""),
                            "files": [entry(p) for p in sorted(ps)]} for e, ps in engines.items()},
            "models": {place: [entry(p) for p in sorted(ps)] for place, ps in models.items()},
            "clips": {name(p): h for p, h in hashes(clip_files()).items()},
            "support": {k: {x: v[x] for x in keep if v.get(x)} for k, v in sorted(support.items())}}
    LOCK.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf8", newline="\n")
    big = {x["file"]: x for ps in lock["models"].values() for x in ps if x["bytes"] > 10**7}.values()
    print(f"{LOCK.name}: {len(lock['clips'])} clip files, {len(big)} weight files, {sum('from' in x or 'made' in x for x in big)} of them with their source, "
          f"{time.time() - begun:.0f} s")
    for x in big:
        if "from" not in x and "made" not in x:
            print("  no source:", x["file"])


def origins():
    """{sha256: repository@revision/file} of the large files of REPOSITORIES."""
    def ask(repo):
        request = urllib.request.Request(f"https://huggingface.co/api/models/{repo}?blobs=true", headers={"User-Agent": "benchmark-lock"})
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                data = json.load(r)
        except OSError as e:
            print(f"  {repo}: {e}")
            return {}
        return {s["lfs"]["sha256"]: f"{repo}@{data['sha']}/{s['rfilename']}" for s in data["siblings"] if s.get("lfs")}
    with ThreadPoolExecutor(4) as pool:
        return {k: v for found in pool.map(ask, REPOSITORIES) for k, v in found.items()}


def path_of(name):
    root, _, rest = name.partition("/")
    roots = {"arena": MORE, "trit": ROOT, "home": Path.home()}
    return roots[root] / rest if root in roots else Path(name)


def load(library=None):
    """The lock. Trit's library is the one that it names, whatever TRIT_LIB says, or `library` for a dry run."""
    if not LOCK.exists():
        raise SystemExit(f"{LOCK} is missing: `arena.py lock` writes it")
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    if library:
        lock["trit_commit"] = f"another library, {library}"
        lock["engines"]["trit"]["files"] = [{"file": library.resolve().as_posix(), "sha256": sha256(library)}]
    os.environ["TRIT_LIB"] = str(path_of(lock["engines"]["trit"]["files"][0]["file"]))
    return lock


def speeds():
    return json.loads(SPEEDS.read_text(encoding="utf8")) if SPEEDS.exists() else {}


def differences(lock, engines, models):
    """What is not as the lock says, for these engines and models."""
    want = dict(lock["clips"])
    for place in [f"{e}/{m}" for e in engines for m in models if f"{e}/{m}" in lock["models"]]:
        want |= {x["file"]: x["sha256"] for x in lock["models"][place]}
    for engine in [*engines, "shared"]:
        want |= {x["file"]: x["sha256"] for x in lock["engines"][engine]["files"]}
    paths = {n: path_of(n) for n in want}
    have = hashes([p for p in paths.values() if p.exists()])
    out = [f"{n}: {'other bytes' if paths[n] in have else 'missing'}" for n, h in want.items() if have.get(paths[n]) != h]
    out += [f"bench/{f}: the harness changed" for f, h in lock["harness"].items() if sha256(BENCH / f) != h]
    out += [f"the Python environment {n} has other packages" for n, found in packages().items() if found != lock["packages"][n]]
    return out + (["the settings changed"] if json.loads(json.dumps(settings())) != lock["settings"] else [])


def check(lock, engines, model):
    """Before each session: stops when something differs."""
    wrong = differences(lock, sorted(engines), [model])
    if wrong:
        raise SystemExit("this is not what the lock says:\n  " + "\n  ".join(wrong[:20]))


def damaged():
    """The files of the engine packages that are not what their package says (its RECORD has the SHA-256 of each)."""
    want = {}
    for record in {p for e in ENGINES for p in engine_files(e) if p.name == "RECORD"}:
        for path, digest, _ in csv.reader(record.read_text(encoding="utf8").splitlines()):
            if digest and path.endswith((".dll", ".pyd", ".py")):
                want[(record.parent.parent / path).resolve()] = base64.urlsafe_b64decode(digest.partition("=")[2] + "=").hex()
    have = hashes([p for p in want if p.exists()])
    return [f"{p}: {'other bytes' if p in have else 'missing'}" for p, h in want.items() if have.get(p) != h]


def smallest(lock, engine, device):
    """The model with the smallest files that this engine runs on this device."""
    runs = [m for m in MODELS if lock["support"].get(f"{engine}/{m}/{device}", {}).get("state") == "runs"]
    return min(runs, key=lambda m: sum(x["bytes"] for x in lock["models"][f"{engine}/{m}"]), default=None)


def check_all(lock):
    """All that can stop the benchmark later, looked at now: returns 1 when something is wrong. It needs no network."""
    problems = []

    def say(what, wrong):
        print(f"{'ok     ' if not wrong else 'PROBLEM'} {what}", *wrong[:12], sep="\n        ", flush=True)
        problems.extend(wrong)

    free = shutil.disk_usage(MORE).free / 1e9
    say(f"disk: {free:.0f} GB free, {FREE_GB} GB needed", [] if free >= FREE_GB else [f"free {FREE_GB - free:.0f} GB more"])
    import arena_plan
    now = arena_plan.machine()
    say(f"computer: {now['cpu']}, {now.get('gpu') or 'no NVIDIA card'}, driver {now.get('driver')}, power plan {now['power_plan']}, started {now['boot']}",
        [] if now.get("gpu") else ["nvidia-smi gives no answer"])
    import winreg
    waiting = []
    for key in (r"SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired",
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending"):
        try:
            winreg.CloseKey(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key))
            waiting = ["Windows Update waits for a restart and can do it in the night: restart first"]
        except OSError:
            pass
    say("no restart of Windows Update is waiting", waiting)
    begun = time.time()
    say(f"files: {len(lock['clips'])} clips and references, the models, and the engines, all by SHA-256", differences(lock, ENGINES, MODELS))
    say(f"packages: every library and script of the Python engines ({time.time() - begun:.0f} s)", damaged())
    if problems:  # an engine with a wrong file says nothing new
        print(f"\n{len(problems)} problems. Nothing was measured.")
        return 1
    print("one clip through every engine, on the CPU and on the GPU, without a network:", flush=True)
    out = MORE / "check"
    for engine in ENGINES:
        for device in ("cpu", "cuda"):
            if model := smallest(lock, engine, device):
                row = counted({"cases": [], "engine": engine, "model": model, "device": device, "threads": CORES, "callers": 1, "beam": 1,
                               "part": "check", "round": 0, "idle_w": 0.0}, out, 300)[0]
                say(f"{engine}, {model}, {device}: {row.get('first', '')[:60]}", [row["error"][:300]] if "error" in row else [])
    print(f"\n{len(problems)} problems." + (" Nothing was measured." if problems else " All is here."))
    return 1 if problems else 0


def stay_awake():
    """Windows does not sleep while this process lives."""
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)
