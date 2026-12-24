"""The engines of bench/arena.py. One adapter for each: it loads a model with a `Setting` and returns an
`Engine`. The settings for long recordings, folders, and callers are those that the engine's own
documentation gives. Which engine reads which model from which file: bench/arena_matrix.py."""
import atexit
import ctypes as c
import json
import os
import socket
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Callable

import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TRIT_ROOT", BENCH.parent))  # the checkout that has models/ and target/
FILES = ROOT / "target/arena"  # the engines of comparison.md
MORE = Path(os.environ.get("ARENA_FILES", ROOT / "target/x100/arena"))  # engines and models that came later
CORES = os.cpu_count() // 2


@dataclass(frozen=True)
class Setting:
    """What the harness asks for. An adapter passes it on, or says in `Engine.settings` that it cannot."""
    device: str = "cpu"
    threads: int = CORES
    callers: int = 1  # how many threads will call at the same time
    beam: int = 1
    batch: int = 16
    pinned: bool = True  # Trit only: False gives it its own number of threads by TRIT_THREADS, which turns pinning off


@dataclass
class Engine:
    one: Callable  # samples at 16 kHz -> text, for one short clip
    version: str
    settings: str = ""
    long: Callable | None = None  # samples -> text, for one long recording
    many: Callable | None = None  # clips -> texts, for a folder
    caller: Callable | None = None  # number of the thread -> its own `one`; None: the threads share `one`
    file: Callable | None = None  # path of a WAV file at any rate -> text; None: it takes only samples at 16 kHz
    close: Callable = lambda: None
    pid: int = field(default_factory=os.getpid)  # the process that holds the model


def groups(clips, size):
    """Batches of clips that are about equally long, as batching engines want them: lists of indices."""
    order = sorted(range(len(clips)), key=lambda i: -len(clips[i]))
    return [order[i:i + size] for i in range(0, len(order), size)]


def in_batches(run, size):
    """`run` takes a list of clips; this gives it all the clips, `size` at a time."""
    def many(clips):
        texts = [""] * len(clips)
        for group in groups(clips, size):
            for i, text in zip(group, run([clips[i] for i in group])):
                texts[i] = text
        return texts
    return many


def in_threads(one, count):
    def many(clips):
        with ThreadPoolExecutor(count) as pool:
            return list(pool.map(one, clips))
    return many


def pieces(samples, spans, most=30.0):
    """Cuts a recording at the pauses that a voice activity detector found: `spans` are its speech
    parts in seconds. Neighbours are joined up to `most` seconds."""
    joined = []
    for start, end in spans:
        if joined and end - joined[-1][0] <= most:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return [samples[int(s * 16000):int(e * 16000)] for s, e in joined]


def libraries(*folders):
    """Lets a native engine find its libraries, both ways that Windows looks for them."""
    for folder in folders:
        os.add_dll_directory(str(folder))
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"


def cuda_folders():
    """The CUDA 12 libraries of comparison.md, for the engines that ship none."""
    libraries(*(FILES / "cuda/nvidia").glob("*/bin"))


def trit(s, model, threads=1):
    """`TRIT_THREADS` turns the pinning of Trit's threads off, so it is set only for another number than
    Trit takes by itself. The harness counts the threads that worked and the report shows both."""
    if s.device == "cpu" and (s.threads != CORES or not s.pinned):
        os.environ["TRIT_THREADS"] = str(s.threads)
    import sys
    sys.path.insert(0, str(BENCH.parent / "bindings/python"))
    import trit as t
    failed = []
    t.set_log(failed.append)  # a call that left the GPU must not count as a GPU run
    engine = t.Trit(model, device="cpu" if s.device == "cpu" else "gpu")

    def checked(run):
        def one(x):
            text = run(x, language="en", beam=s.beam)
            if failed:
                raise RuntimeError(failed[0])
            return text
        return one

    one = checked(engine.transcribe)
    where = t.gpu_info() if s.device != "cpu" else "pinned" if "TRIT_THREADS" not in os.environ else "not pinned"
    return Engine(one, t.version(), where, many=in_threads(one, threads) if threads > 1 else None,
                  file=checked(engine.transcribe_wav), close=engine.close)


def faster_whisper(s, folder, batch=True):
    import ctranslate2
    import faster_whisper as fw
    if s.device == "cuda":
        cuda_folders()
    model = fw.WhisperModel(str(folder), device=s.device, compute_type="float16" if s.device == "cuda" else "int8",
                            cpu_threads=max(1, s.threads // s.callers), num_workers=s.callers)
    text = lambda segments: " ".join(part.text.strip() for part in segments)

    def one(x):  # a path or samples
        return text(model.transcribe(x, language="en", beam_size=s.beam, without_timestamps=True, condition_on_previous_text=False)[0])

    pipeline = fw.BatchedInferencePipeline(model)

    def many(clips):
        # One "recording" of all the clips, with the place of each clip instead of the detector.
        texts = [one(clip) if len(clip) > 30 * 16000 else "" for clip in clips]
        short = [i for i in range(len(clips)) if len(clips[i]) <= 30 * 16000]
        ends = np.cumsum([len(clips[i]) for i in short]) / 16000
        places = [{"start": a, "end": b} for a, b in zip(np.concatenate([[0.0], ends[:-1]]), ends)]
        for part in pipeline.transcribe(np.concatenate([clips[i] for i in short]), language="en", beam_size=s.beam,
                                        batch_size=s.batch, clip_timestamps=places)[0]:
            texts[short[int(np.searchsorted(ends, (part.start + part.end) / 2))]] += part.text
        return texts

    return Engine(one, f"{fw.__version__}, CTranslate2 {ctranslate2.__version__}", f"long and folder: batches of {s.batch}, Silero VAD",
                  long=lambda x: text(pipeline.transcribe(x, language="en", beam_size=s.beam, batch_size=s.batch)[0]), many=many, file=lambda p: one(str(p)))


def whisperx(s, folder):
    if s.device == "cuda":
        import torch  # noqa: F401  its CUDA libraries serve CTranslate2 too
    import whisperx as w
    model = w.load_model(str(folder), s.device, compute_type="float16" if s.device == "cuda" else "int8", language="en",
                         vad_method="silero", threads=s.threads, asr_options={"beam_size": s.beam})
    run = lambda x: " ".join(part["text"].strip() for part in model.transcribe(x, batch_size=s.batch, language="en")["segments"])
    return Engine(run, version("whisperx"), f"Silero VAD, batches of {s.batch}")


def whisper_cpp(s, file, parakeet=False):
    """whisper.cpp through bench/arena_whisper.cpp. Its release reads Parakeet v3 too."""
    folder = MORE / "dl/whispercpp-cuda/x/Release" if s.device == "cuda" else FILES / "wbuild/bin/Release"
    libraries(folder)
    lib = c.CDLL(str(folder / "arena_whisper.dll"))
    lib.version.restype = lib.recognize.restype = lib.parakeet_recognize.restype = c.c_char_p
    lib.open_model.restype = lib.open_state.restype = lib.parakeet_open.restype = c.c_void_p
    lib.open_model.argtypes = lib.parakeet_open.argtypes = [c.c_char_p, c.c_char_p, c.c_int]
    lib.open_state.argtypes = [c.c_void_p]
    lib.recognize.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_char_p, c.c_int]
    lib.parakeet_recognize.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
    context = (lib.parakeet_open if parakeet else lib.open_model)(os.fsencode(file), os.fsencode(folder), s.device == "cuda")
    if not context:
        raise RuntimeError("whisper.cpp did not load the model")
    threads = max(1, s.threads // s.callers)

    def runner(state):
        def run(x, long=False):
            if parakeet:
                text = lib.parakeet_recognize(context, x.ctypes.data, len(x), threads)
            else:
                text = lib.recognize(context, state, x.ctypes.data, len(x), threads, s.beam, long, None, 1)
            if text is None:
                raise RuntimeError("whisper.cpp failed")
            return text.decode(errors="replace").strip()
        return run

    one = runner(None)
    if parakeet and s.callers > 1:
        raise RuntimeError("parakeet_full is \"not thread safe for same context\" (parakeet.h, v1.9.6)")
    return Engine(one, lib.version().decode(), "flash attention" + ("" if parakeet else ", timestamps on long recordings"),
                  long=lambda x: one(x, True), caller=lambda i: runner(lib.open_state(context)) if s.callers > 1 else one)


def transcribe_cpp(s, file):
    if s.device == "cuda":
        cuda_folders()  # before the import, which looks for the backends
    import transcribe_cpp as t
    # "Load one Model per worker for parallelism": calls on one model wait for each other.
    models = [t.Model(str(file), backend=s.device) for _ in range(s.callers)]
    sessions = [m.session(n_threads=max(1, s.threads // s.callers)) for m in models]
    runner = lambda session: lambda x: session.run(x, language="en").text
    batched = lambda clips: [r.text for r in sessions[0].run_batch(clips, language="en")]
    return Engine(runner(sessions[0]), t.native_version(), f"{models[0].backend}, folder: run_batch of {s.batch}",
                  many=in_batches(batched, s.batch), caller=lambda i: runner(sessions[i]))


def parakeet_cpp(s, file):
    folders = [*(MORE / "dl/parakeetcpp-cuda/x").glob("*/")] if s.device == "cuda" else [FILES / "pbuild/Release"]
    libraries(*folders)
    lib = c.CDLL(str(next(f / "parakeet.dll" for f in folders if (f / "parakeet.dll").exists())))
    P, S, I = c.c_void_p, c.c_char_p, c.c_int
    for name, result, *params in [
            ("load", P, S), ("load_error", S), ("last_error", S, P), ("free_string", None, P),
            ("transcribe_pcm", P, P, P, I, I, I), ("transcribe_path", P, P, S, I), ("transcribe_pcm_batch", I, P, P, P, I, I, I, P),
            ("set_concurrency", I, P, I, I), ("vad_pcm_json", P, P, P, I, I, S)]:
        f = getattr(lib, "parakeet_capi_" + name)
        f.restype, f.argtypes = result, params
    context = lib.parakeet_capi_load(os.fsencode(file))
    if not context:
        raise RuntimeError(lib.parakeet_capi_load_error().decode())
    if s.device == "cpu":
        # The number of threads belongs to a pool of two backends or more (docs/concurrency.md). One caller uses one.
        lib.parakeet_capi_set_concurrency(context, max(2, s.callers), max(1, s.threads // s.callers))

    def take(pointer):
        if not pointer:
            raise RuntimeError(lib.parakeet_capi_last_error(context).decode())
        text = c.string_at(pointer).decode()
        lib.parakeet_capi_free_string(pointer)
        return text

    def batched(clips):
        n = len(clips)
        out = (P * n)()
        if lib.parakeet_capi_transcribe_pcm_batch(context, (P * n)(*[x.ctypes.data for x in clips]), (I * n)(*map(len, clips)), n, 16000, 2, out):
            raise RuntimeError(lib.parakeet_capi_last_error(context).decode())
        return [take(p) for p in out]

    detector = lib.parakeet_capi_load(os.fsencode(MORE / "models/silero/silero-vad-f16.gguf"))

    def long(x):
        found = json.loads(take(lib.parakeet_capi_vad_pcm_json(detector, x.ctypes.data, len(x), 16000, None)))
        return " ".join(in_batches(batched, s.batch)(pieces(x, [(part["start"], part["end"]) for part in found["segments"]])))

    return Engine(lambda x: take(lib.parakeet_capi_transcribe_pcm(context, x.ctypes.data, len(x), 16000, 2)), "0.6.1",
                  f"long: Silero VAD to 30 s; long and folder: batches of {s.batch}", long=long, many=in_batches(batched, s.batch),
                  file=lambda p: take(lib.parakeet_capi_transcribe_path(context, os.fsencode(p), 2)))


class Backend(c.Structure):
    _fields_ = [("backend", c.c_char_p), ("device", c.c_int), ("threads", c.c_int)]


def audio_cpp(s, model, family, session_options=()):
    if s.device == "cuda":
        cuda_folders()
    lib = c.CDLL(str(FILES / ("acuda" if s.device == "cuda" else "alib") / "libs/audiocpp.dll"))
    P, S, I = c.c_void_p, c.c_char_p, c.c_int
    lib.audiocpp_last_error.restype = lib.audiocpp_build_version.restype = S
    lib.audiocpp_request_create.restype = lib.audiocpp_options_create.restype = P

    def call(name, *arguments):
        if getattr(lib, "audiocpp_" + name)(*arguments):
            raise RuntimeError(f"{name}: {lib.audiocpp_last_error().decode()}")

    registry, net = P(), P()
    call("registry_create", None, c.byref(registry))
    call("model_load", registry, S(os.fsencode(model)), (S * 4)(family.encode(), None, None, None), None, c.byref(net))
    options = P(lib.audiocpp_options_create())
    for key, value in session_options:
        call("options_set", options, S(f"{family}.{key}".encode()), S(value.encode()))
    backend = Backend(s.device.encode(), 0, max(1, s.threads // s.callers))
    said = [("language", "en")] * (family != "parakeet_tdt") + [("num_beams", str(s.beam))] * (s.beam > 1)

    def open_session():
        session, actual = P(), S()
        call("session_create", net, S(b"asr"), S(b"offline"), c.byref(backend), options, c.byref(session))
        call("session_backend", session, c.byref(actual), None, None, None)
        if actual.value != s.device.encode():
            raise RuntimeError(f"audio.cpp uses {actual.value}")
        return session

    def request(x, rate=16000):
        r = P(lib.audiocpp_request_create())
        for key, value in said:
            call("request_set_option", r, S(key.encode()), S(value.encode()))
        call("request_set_audio", r, P(x.ctypes.data), c.c_size_t(len(x)), I(rate), I(1))
        return r

    def read(result):
        text = S()
        call("result_text", result, c.byref(text), None)
        words = (text.value or b"").decode()  # before the result goes: the text is part of it
        lib.audiocpp_result_free(result)
        return words

    def runner(session):
        def one(x, rate=16000):
            r, result = request(x, rate), P()
            try:
                call("session_run", session, r, c.byref(result))
                return read(result)
            finally:
                lib.audiocpp_request_free(r)
        return one

    main = open_session()

    def batched(clips):
        requests, results = [request(x) for x in clips], (P * len(clips))()
        try:
            call("session_run_batch", main, (P * len(clips))(*[r.value for r in requests]), c.c_size_t(len(clips)), results)
            return [read(P(p)) for p in results]
        finally:
            for r in requests:
                lib.audiocpp_request_free(r)

    native = bool(lib.audiocpp_session_supports_batch(main))
    one = runner(main)
    return Engine(one, lib.audiocpp_build_version().decode(),
                  ", ".join([*(f"{k}={v}" for k, v in session_options), f"folder: native batches of {s.batch}" if native else "no native batches"]),
                  many=in_batches(batched, s.batch) if native else None, caller=lambda i: runner(open_session()) if i else one,
                  file=lambda p: one(*read_wav(p)))


def read_wav(path):
    """(mono float32 samples, rate) of a 16-bit WAV file."""
    import wave
    with wave.open(str(path)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, w.getnchannels())
        return np.ascontiguousarray(pcm.mean(axis=1), dtype=np.float32) / 32767.0, w.getframerate()


def sherpa(s, make, folder):
    if s.device == "cuda":
        cuda_folders()
    import sherpa_onnx as o
    recognizer = make(o, folder, s.threads if s.device == "cpu" else 1, s.device)

    def batched(clips, rate=16000):
        streams = [recognizer.create_stream() for _ in clips]
        for stream, clip in zip(streams, clips):
            stream.accept_waveform(rate, clip)
        recognizer.decode_streams(streams)
        return [stream.result.text for stream in streams]

    def long(x):  # as in python-api-examples/vad-with-non-streaming-asr.py
        config = o.VadModelConfig()
        config.silero_vad.model = str(MORE / "models/silero/silero_vad.onnx")
        config.silero_vad.min_silence_duration = 0.25
        config.silero_vad.max_speech_duration = 29
        config.sample_rate = 16000
        detector, window, parts = o.VoiceActivityDetector(config, buffer_size_in_seconds=100), config.silero_vad.window_size, []

        def take():
            while not detector.empty():
                parts.append(np.array(detector.front.samples, dtype=np.float32))
                detector.pop()
        for i in range(0, len(x), window):
            detector.accept_waveform(x[i:i + window])
            take()
        detector.flush()
        take()
        return " ".join(in_batches(batched, s.batch)(parts))

    return Engine(lambda x: batched([x])[0], o.__version__, f"long: Silero VAD; long and folder: decode_streams of {s.batch}",
                  long=long, many=in_batches(batched, s.batch), file=lambda p: batched([read_wav(p)[0]], read_wav(p)[1])[0])


def pick(folder, stem):
    return str(next(folder.glob(f"*{stem}*.onnx")))


def sherpa_tdt(o, folder, threads, provider):
    return o.OfflineRecognizer.from_transducer(
        encoder=pick(folder, "encoder"), decoder=pick(folder, "decoder"), joiner=pick(folder, "joiner"), tokens=str(folder / "tokens.txt"),
        model_type="nemo_transducer", num_threads=threads, decoding_method="greedy_search", provider=provider)


def sherpa_whisper(o, folder, threads, provider):
    return o.OfflineRecognizer.from_whisper(encoder=pick(folder, "encoder"), decoder=pick(folder, "decoder"),
                                            tokens=str(next(folder.glob("*tokens.txt"))), language="en", num_threads=threads, provider=provider)


def sherpa_cohere(o, folder, threads, provider):
    return o.OfflineRecognizer.from_cohere_transcribe(encoder=str(folder / "encoder.onnx"), decoder=str(folder / "decoder.onnx"),
                                                      tokens=str(folder / "tokens.txt"), language="en", num_threads=threads, provider=provider)


def sherpa_moonshine(o, folder, threads, provider):
    return o.OfflineRecognizer.from_moonshine(preprocessor=pick(folder, "preprocess"), encoder=pick(folder, "encode."),
                                              uncached_decoder=pick(folder, "uncached_decode"), cached_decoder=pick(folder, "cached_decode"),
                                              tokens=str(folder / "tokens.txt"), num_threads=threads, provider=provider)


def onnx_asr(s, name, folder, quantization):
    import onnx_asr as o
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, s.threads // s.callers)
    if s.device == "cuda":
        ort.preload_dlls()  # CUDA 13 from the packages of onnxruntime-gpu[cuda,cudnn]
    providers = ["CUDAExecutionProvider" if s.device == "cuda" else "CPUExecutionProvider"]
    model = o.load_model(name, path=folder, quantization=quantization, providers=providers, sess_options=options)
    for part in vars(model.asr).values():  # ONNX Runtime goes to the CPU without an error
        if isinstance(part, ort.InferenceSession) and "encoder" in str(part._model_path) and part.get_providers()[0] != providers[0]:
            raise RuntimeError(f"ONNX Runtime uses {part.get_providers()}")
    said = {"language": "en"} if name == "whisper" else {}
    cut = model.with_vad(o.load_vad("silero", providers=["CPUExecutionProvider"]), max_speech_duration_s=29)
    return Engine(lambda x: model.recognize(x, sample_rate=16000, **said), f"{version('onnx-asr')}, ONNX Runtime {ort.__version__}",
                  f"long: Silero VAD; long and folder: batches of {s.batch}",
                  long=lambda x: " ".join(p.text for p in cut.recognize(x, sample_rate=16000, batch_size=s.batch, **said)),
                  many=in_batches(lambda clips: model.recognize(clips, sample_rate=16000, **said), s.batch), file=lambda p: model.recognize(str(p), **said))


def torch_threads(count):
    import torch
    torch.set_num_threads(count)
    return torch


def nemo(s, file):
    import logging
    torch = torch_threads(max(1, s.threads // s.callers))
    import nemo as package
    from nemo.collections.asr.models import ASRModel
    from nemo.utils import logging as nemo_log
    nemo_log.setLevel(logging.ERROR)
    model = ASRModel.restore_from(str(file), map_location=s.device).eval()
    if s.device == "cuda":
        model.to(torch.bfloat16)  # as nemo_asr/run_eval.py of the Open ASR Leaderboard
    model.cfg.decoding.strategy = "greedy_batch"
    model.change_decoding_strategy(model.cfg.decoding, verbose=False)
    size = max(s.batch, 32)

    def batched(clips):
        with torch.inference_mode():
            return [h.text for h in model.transcribe(clips, batch_size=size, verbose=False)]

    def long(x):  # as nemo_asr/run_eval.py of the leaderboard cuts long recordings
        return " ".join(batched([x[i:i + 480000] for i in range(0, len(x), 480000)]))

    return Engine(lambda x: batched([x])[0], f"{package.__version__}, PyTorch {torch.__version__}",
                  f"greedy_batch, long: 30 s chunks; long and folder: batches of {size}", long=long, many=in_batches(batched, size * 4),
                  file=lambda p: batched([str(p)])[0])


def nemo_speech(s, file):
    """NVIDIA's NeMo-Speech.cpp through its C API, which has no number of threads."""
    def structure(*fields):
        class Config(c.Structure):
            _fields_ = [("size", c.c_size_t), *fields]
        return Config

    P, S, I = c.c_void_p, c.c_char_p, c.c_int32
    dll = next((MORE / f"dl/nemo-speech-{s.device}/x").rglob("nemo_speech_asr_c*.dll"))
    libraries(dll.parent)
    lib = c.CDLL(str(dll))
    for name in ("last_error", "version", "result_transcript"):
        getattr(lib, "nemo_speech_asr_" + name).restype = S
    lib.nemo_speech_asr_recognize_f32.argtypes = [P, P, P, c.c_size_t, I, P]
    lib.nemo_speech_asr_result_transcript.argtypes = [P, c.c_size_t]
    lib.nemo_speech_asr_result_destroy.argtypes = [P]
    Where = structure(("gpu", I))
    Model = structure(("path", S), ("name", S))
    Batching = structure(("enable", c.c_bool), ("max_batch_size", I), ("max_queue_delay_us", I),
                         ("max_queue_depth", I), ("ingress_cohort_delay_us", I), ("state_arena_slots", I))
    Config = structure(*[(name, P) for name in "backend model streaming decoder vad endpointing postproc diar batching salm".split()])
    lanes = max(s.batch, s.callers)
    where = Where(c.sizeof(Where), 0 if s.device == "cuda" else -1)
    model = Model(c.sizeof(Model), os.fsencode(file), None)
    batching = Batching(c.sizeof(Batching), True, lanes, 5000, 2048, 20000, lanes)
    config = Config(size=c.sizeof(Config), backend=c.addressof(where), model=c.addressof(model), batching=c.addressof(batching) if s.callers > 1 else None)
    handle = P()
    if lib.nemo_speech_asr_create(c.byref(config), c.byref(handle)):
        raise RuntimeError(lib.nemo_speech_asr_last_error().decode())

    def one(x, rate=16000):
        result = P()
        if lib.nemo_speech_asr_recognize_f32(handle, None, x.ctypes.data, len(x), rate, c.byref(result)):
            raise RuntimeError(lib.nemo_speech_asr_last_error().decode())
        text = lib.nemo_speech_asr_result_transcript(result, 0).decode()
        lib.nemo_speech_asr_result_destroy(result)
        return text

    return Engine(one, lib.nemo_speech_asr_version().decode().split()[-1], f"long: one pass; {'batches of up to ' + str(lanes) if s.callers > 1 else 'no batches'}",
                  many=in_threads(one, s.callers) if s.callers > 1 else None, file=lambda p: one(*read_wav(p)))


def wavo(s, name, told=True):
    """wavo through its server: the only way into it from another program."""
    exe = next((MORE / "dl/wavo/x").rglob("wavo.exe"))
    with socket.socket() as free:  # never the server of an earlier run
        free.bind(("127.0.0.1", 0))
        port = str(free.getsockname()[1])
    server = subprocess.Popen([str(exe), "serve", name, "--port", port, "--backend", "gpu" if s.device != "cpu" else "cpu"],
                              stdout=subprocess.DEVNULL, env=os.environ | {"HF_HOME": str(MORE / "models/wavo-hf")})
    atexit.register(server.kill)  # also when a run fails

    def post(wav):
        edge = "arena-boundary"
        part = lambda key, value: f"--{edge}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n"
        body = (part("model", "whisper-1") + (part("language", "en") if told else "") + f"--{edge}\r\nContent-Disposition: form-data; "
                "name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode() + wav + f"\r\n--{edge}--\r\n".encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=body,
                                         headers={"Content-Type": f"multipart/form-data; boundary={edge}"})
        try:
            with urllib.request.urlopen(request, timeout=900) as r:
                return json.loads(r.read())["text"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"wavo: {e.read().decode(errors='replace')[:300]}") from None

    def one(x):
        import io
        import wave
        wav = io.BytesIO()
        with wave.open(wav, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
            w.writeframes((x * 32767).astype(np.int16).tobytes())
        return post(wav.getvalue())

    for _ in range(1200):
        if server.poll() is not None:
            raise RuntimeError("wavo ended at the start")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
            break
        except OSError:
            time.sleep(0.05)
    return Engine(one, "0.10.0", f"its server, {'Vulkan' if s.device != 'cpu' else 'CPU'}, no batches", file=lambda p: post(Path(p).read_bytes()),
                  close=server.kill, pid=server.pid)


def hf_whisper(s, repo):
    """The pipeline of insanely-fast-whisper: 30 s chunks with overlap, a batch, half precision, SDPA."""
    torch = torch_threads(max(1, s.threads // s.callers))
    import transformers as h
    pipe = h.pipeline("automatic-speech-recognition", model=str(repo), dtype=torch.float16 if s.device == "cuda" else torch.float32,
                      device=s.device, model_kwargs={"attn_implementation": "sdpa"})
    options = {"num_beams": s.beam} | ({} if str(repo).endswith(".en") else {"language": "en", "task": "transcribe"})
    raw = lambda x: {"raw": x, "sampling_rate": 16000}
    run = lambda x, **more: pipe(x, generate_kwargs=options, **more)
    size = max(s.batch, 24)
    return Engine(lambda x: run(raw(x), return_timestamps=len(x) > 480000)["text"], f"{h.__version__}, PyTorch {torch.__version__}",
                  f"SDPA, long: 30 s chunks; long and folder: batches of {size}",
                  long=lambda x: run(raw(x), chunk_length_s=30, batch_size=size, return_timestamps=True)["text"],
                  many=in_batches(lambda clips: [r["text"] for r in run([raw(x) for x in clips], chunk_length_s=30, batch_size=size)], size * 4))


def hf_model(s, folder, kind):
    """Cohere Transcribe 2, Parakeet, and Moonshine in Transformers."""
    torch = torch_threads(max(1, s.threads // s.callers))
    import transformers as h
    folder = str(folder)
    processor = h.AutoProcessor.from_pretrained(folder)
    make = {"cohere": h.AutoModelForSpeechSeq2Seq, "moonshine": h.AutoModelForSpeechSeq2Seq, "tdt": getattr(h, "ParakeetForTDT", None)}[kind]
    half = torch.bfloat16 if s.device == "cuda" and kind != "moonshine" else torch.float16 if s.device == "cuda" else torch.float32
    model, told = make.from_pretrained(folder, dtype=half, output_loading_info=True)
    if told["missing_keys"]:  # Transformers fills them with random numbers and goes on
        raise RuntimeError(f"{len(told['missing_keys'])} weights are not in the file for this class, for example {sorted(told['missing_keys'])[0]}")
    model = model.to(s.device).eval()

    @torch.inference_mode()
    def batched(clips):
        if kind == "cohere":
            inputs = processor.apply_transcription_request(clips, language="en")
            index = inputs.pop("audio_chunk_index")
        else:
            inputs = processor(clips, sampling_rate=16000, return_tensors="pt", padding=True)
            index = [(i, None) for i in range(len(clips))]
        inputs = inputs.to(s.device, dtype=model.dtype)
        limit = {"cohere": {"max_new_tokens": 448, "num_beams": s.beam}, "tdt": {},
                 "moonshine": {"max_new_tokens": int(max(map(len, clips)) / 16000 * 6.5) + 10, "num_beams": s.beam}}[kind]
        rows = []
        for i in range(0, len(index), s.batch):  # a long recording is many rows: one batch at a time
            out = model.generate(**{k: v[i:i + s.batch] for k, v in inputs.items()}, **limit)
            rows += processor.batch_decode(getattr(out, "sequences", out), skip_special_tokens=True)
        texts = [""] * len(clips)
        for (clip, _), text in zip(index, rows):
            texts[clip] = f"{texts[clip]} {text}".strip()
        return texts

    return Engine(lambda x: batched([x])[0], f"{h.__version__}, PyTorch {torch.__version__}", f"folder: batches of {s.batch}", many=in_batches(batched, s.batch))
