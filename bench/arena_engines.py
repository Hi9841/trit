"""The engines of bench/arena.py: each at the settings that its own documentation gives for long
recordings, for many files, and for many callers. Only Windows builds and Python packages.

A loader gets (device, callers) and returns an Engine. `callers` is the number of threads that will
call at the same time, for the engines that must know it when they load."""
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
MORE = Path(os.environ.get("ARENA_FILES", ROOT / "target/x100/arena"))  # the engines that only the arena runs
MODELS = ROOT / "models"
CORES = os.cpu_count() // 2


@dataclass
class Engine:
    one: Callable  # samples -> text, for one short clip
    version: str
    settings: str
    long: Callable | None = None  # samples -> text, for one long recording
    many: Callable | None = None  # clips -> texts, for a folder
    caller: Callable | None = None  # number of the thread -> its own `one`; None: the threads share `one`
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


def cuda_folders():
    """The CUDA libraries of comparison.md, for the engines that ship none."""
    for folder in (FILES / "cuda/nvidia").glob("*/bin"):
        os.add_dll_directory(str(folder))
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"


# Trit

def trit(model, beam=0, threads=1):
    def load(device, callers):
        import sys
        sys.path.insert(0, str(BENCH.parent / "bindings/python"))
        import trit as t
        failed = []
        t.set_log(failed.append)  # a call that left the GPU must not count as a GPU run
        engine = t.Trit(MODELS / model if (MODELS / model).is_dir() else ROOT / model,
                        device="gpu" if device == "cuda" else "cpu")

        def one(samples):
            text = engine.transcribe(samples, language="en", beam=beam)
            if failed:
                raise RuntimeError(failed[0])
            return text

        where = t.gpu_info() if device == "cuda" else "CPU"
        return Engine(one, t.version(), f"{where}, beam {beam or 'default'}, {threads} thread(s) for a folder",
                      many=in_threads(one, threads), close=engine.close)
    return load


# CTranslate2

def faster_whisper(folder, beam=5, batch=0, kind=None, **model_options):
    def load(device, callers):
        import ctranslate2
        import faster_whisper as fw
        if device == "cuda":
            cuda_folders()
        compute = kind or ("float16" if device == "cuda" else "int8")
        model = fw.WhisperModel(str(FILES / folder), device=device, compute_type=compute,
                                cpu_threads=CORES // callers, num_workers=callers, **model_options)
        text = lambda segments: " ".join(s.text.strip() for s in segments)

        def one(samples):
            return text(model.transcribe(samples, language="en", beam_size=beam, without_timestamps=True,
                                         condition_on_previous_text=False)[0])

        version = f"{fw.__version__}, CTranslate2 {ctranslate2.__version__}"
        if not batch:
            return Engine(one, version, f"{compute}, beam {beam}, one window after the other (defaults)",
                          long=lambda samples: text(model.transcribe(samples, language="en", beam_size=beam)[0]))
        pipeline = fw.BatchedInferencePipeline(model)

        def many(clips):
            # One "recording" of all the clips, with the place of each clip instead of the detector.
            texts = [one(clip) if len(clip) > 30 * 16000 else "" for clip in clips]
            short = [i for i in range(len(clips)) if len(clips[i]) <= 30 * 16000]
            ends = np.cumsum([len(clips[i]) for i in short]) / 16000
            starts = np.concatenate([[0.0], ends[:-1]])
            places = [{"start": s, "end": e} for s, e in zip(starts, ends)]
            segments, _ = pipeline.transcribe(np.concatenate([clips[i] for i in short]), language="en",
                                              beam_size=beam, batch_size=batch, clip_timestamps=places)
            for segment in segments:
                at = int(np.searchsorted(ends, (segment.start + segment.end) / 2))
                texts[short[at]] += segment.text
            return texts

        return Engine(one, version, f"{compute}, beam {beam}, BatchedInferencePipeline, batch {batch}, Silero VAD",
                      long=lambda samples: text(pipeline.transcribe(samples, language="en", beam_size=beam,
                                                                    batch_size=batch)[0]), many=many)
    return load


def whisperx(folder, batch=16, beam=5):
    def load(device, callers):
        if device == "cuda":
            import torch  # noqa: F401  its CUDA libraries serve CTranslate2 too
        import whisperx as w
        compute = "float16" if device == "cuda" else "int8"
        model = w.load_model(str(FILES / folder), device, compute_type=compute, language="en", vad_method="silero",
                             threads=CORES, asr_options={"beam_size": beam})
        run = lambda samples: " ".join(s["text"].strip() for s in model.transcribe(samples, batch_size=batch, language="en")["segments"])
        return Engine(run, version("whisperx"), f"{compute}, beam {beam}, batch {batch}, Silero VAD")
    return load


# whisper.cpp, through bench/arena_whisper.cpp

def whisper_cpp(file, beam=5, vad=False, processors=1):
    def load(device, callers):
        folder = MORE / "dl/whispercpp-cuda/x/Release" if device == "cuda" else FILES / "wbuild/bin/Release"
        os.add_dll_directory(str(folder))
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"  # where its CUDA backend looks
        lib = c.CDLL(str(folder / "arena_whisper.dll"))
        lib.version.restype = lib.recognize.restype = c.c_char_p
        lib.open_model.restype = lib.open_state.restype = c.c_void_p
        lib.open_model.argtypes = [c.c_char_p, c.c_char_p, c.c_int]
        lib.open_state.argtypes = [c.c_void_p]
        lib.recognize.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_char_p, c.c_int]
        context = lib.open_model(os.fsencode(FILES / "ggml" / file), os.fsencode(folder), device == "cuda")
        if not context:
            raise RuntimeError("whisper.cpp did not load the model")
        threads = CORES // callers
        detector = os.fsencode(MORE / "models/silero/ggml-silero-v6.2.0.bin") if vad else None

        def runner(state):
            def run(samples, long=False):
                text = lib.recognize(context, state, samples.ctypes.data, len(samples), threads // processors if long else threads,
                                     beam, long, detector if long else None, processors if long else 1)
                if text is None:
                    raise RuntimeError("whisper.cpp failed")
                return text.decode(errors="replace").strip()
            return run

        one = runner(None)
        return Engine(one, lib.version().decode(),
                      f"Q8_0, beam {beam}, flash attention, {threads} threads"
                      + (", Silero VAD" if vad else "") + (f", {processors} processors" if processors > 1 else ""),
                      long=lambda samples: one(samples, True),
                      caller=lambda i: runner(lib.open_state(context)) if callers > 1 else one)
    return load


# transcribe.cpp

def transcribe_cpp(model, batch=0, vad=False):
    def load(device, callers):
        if device == "cuda":
            cuda_folders()  # before the import, which looks for the backends
        import transcribe_cpp as t
        # "Load one Model per worker for parallelism": calls on one model wait for each other.
        models = [t.Model(str(next((ROOT / model).glob("*.gguf"))), backend=device) for _ in range(callers)]
        sessions = [m.session(n_threads=CORES // callers) for m in models]

        def runner(session):
            return lambda samples: session.run(samples, language="en").text

        one, session = runner(sessions[0]), sessions[0]
        batched = lambda clips: [r.text for r in session.run_batch(clips, language="en")]
        long = None
        if vad:
            detector = t.Model(str(MORE / "models/silero/ggml-silero-v6.2.0.bin"), backend="cpu").vad_session()

            def long(samples):
                spans = [(s.start_sample / 16000, s.end_sample / 16000) for s in detector.run(samples, max_speech_ms=30000, speech_pad_ms=200).segments]
                parts = pieces(samples, spans)
                return " ".join(in_batches(batched, batch)(parts))

        return Engine(one, t.native_version(), f"{models[0].backend}, Q8_0, greedy"
                      + (f", batch {batch}" if batch else "") + (", Silero VAD to 30 s" if vad else ""),
                      long=long, many=in_batches(batched, batch) if batch else None, caller=lambda i: runner(sessions[i]))
    return load


# parakeet.cpp

def parakeet_cpp(file, batch=16, vad=False):
    def load(device, callers):
        folders = [*(MORE / "dl/parakeetcpp-cuda/x").glob("*/")] if device == "cuda" else [FILES / "pbuild/Release"]
        for folder in folders:
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
            os.add_dll_directory(str(folder))
        lib = c.CDLL(str(next(f / "parakeet.dll" for f in folders if (f / "parakeet.dll").exists())))
        P, S, I = c.c_void_p, c.c_char_p, c.c_int
        for name, result, *params in [
                ("load", P, S), ("load_error", S), ("last_error", S, P), ("free_string", None, P),
                ("transcribe_pcm", P, P, P, I, I, I), ("transcribe_pcm_batch", I, P, P, P, I, I, I, P),
                ("set_concurrency", I, P, I, I), ("vad_pcm_json", P, P, P, I, I, S)]:
            f = getattr(lib, "parakeet_capi_" + name)
            f.restype, f.argtypes = result, params
        context = lib.parakeet_capi_load(os.fsencode(file))
        if not context:
            raise RuntimeError(lib.parakeet_capi_load_error().decode())
        workers = lib.parakeet_capi_set_concurrency(context, callers, CORES // callers) if callers > 1 else 1

        def take(pointer):
            if not pointer:
                raise RuntimeError(lib.parakeet_capi_last_error(context).decode())
            text = c.string_at(pointer).decode()
            lib.parakeet_capi_free_string(pointer)
            return text

        one = lambda samples: take(lib.parakeet_capi_transcribe_pcm(context, samples.ctypes.data, len(samples), 16000, 2))

        def batched(clips):
            n = len(clips)
            out = (P * n)()
            if lib.parakeet_capi_transcribe_pcm_batch(context, (P * n)(*[x.ctypes.data for x in clips]),
                                                      (I * n)(*map(len, clips)), n, 16000, 2, out):
                raise RuntimeError(lib.parakeet_capi_last_error(context).decode())
            return [take(p) for p in out]

        long = None
        if vad:
            detector = lib.parakeet_capi_load(os.fsencode(MORE / "models/silero/silero-vad-f16.gguf"))

            def long(samples):
                found = json.loads(take(lib.parakeet_capi_vad_pcm_json(detector, samples.ctypes.data, len(samples), 16000, None)))
                parts = pieces(samples, [(s["start"], s["end"]) for s in found["segments"]])
                return " ".join(in_batches(batched, batch)(parts))

        return Engine(one, "0.6.1", f"Q8_0, {workers} backend(s), batch {batch} for a folder"
                      + (f", long: Silero VAD to 30 s, batch {batch}" if vad else ", long: one pass"),
                      long=long, many=in_batches(batched, batch))
    return load


# audio.cpp

class Backend(c.Structure):
    _fields_ = [("backend", c.c_char_p), ("device", c.c_int), ("threads", c.c_int)]


def audio_cpp(model, family, batch=0, session_options=(), request_options=()):
    def load(device, callers):
        if device == "cuda":
            cuda_folders()
        lib = c.CDLL(str(FILES / ("acuda" if device == "cuda" else "alib") / "libs/audiocpp.dll"))
        P, S, I = c.c_void_p, c.c_char_p, c.c_int
        lib.audiocpp_last_error.restype = lib.audiocpp_build_version.restype = S
        lib.audiocpp_request_create.restype = lib.audiocpp_options_create.restype = P

        def call(name, *arguments):
            if getattr(lib, "audiocpp_" + name)(*arguments):
                raise RuntimeError(f"{name}: {lib.audiocpp_last_error().decode()}")

        registry, net = P(), P()
        call("registry_create", None, c.byref(registry))
        config = (S * 4)(family.encode(), None, None, None)
        call("model_load", registry, S(os.fsencode(model)), config, None, c.byref(net))
        options = P(lib.audiocpp_options_create())
        for key, value in session_options:
            call("options_set", options, S(f"{family}.{key}".encode()), S(value.encode()))
        backend = Backend(device.encode(), 0, CORES // callers)

        def open_session():
            session, actual = P(), S()
            call("session_create", net, S(b"asr"), S(b"offline"), c.byref(backend), options, c.byref(session))
            call("session_backend", session, c.byref(actual), None, None, None)
            if actual.value != device.encode():
                raise RuntimeError(f"audio.cpp uses {actual.value}")
            return session

        def request(samples, extra=()):
            r = P(lib.audiocpp_request_create())
            for key, value in (*([] if family == "parakeet_tdt" else [("language", "en")]), *extra):
                call("request_set_option", r, S(key.encode()), S(value.encode()))
            call("request_set_audio", r, P(samples.ctypes.data), c.c_size_t(len(samples)), I(16000), I(1))
            return r

        def read(result):
            text = S()
            call("result_text", result, c.byref(text), None)
            words = (text.value or b"").decode()  # before the result goes: the text is part of it
            lib.audiocpp_result_free(result)
            return words

        def runner(session, extra=()):
            def one(samples):
                r, result = request(samples, extra), P()
                try:
                    call("session_run", session, r, c.byref(result))
                    return read(result)
                finally:
                    lib.audiocpp_request_free(r)
            return one

        main = open_session()
        native = bool(lib.audiocpp_session_supports_batch(main))

        def batched(clips):
            requests, results = [request(x) for x in clips], (P * len(clips))()
            try:
                call("session_run_batch", main, (P * len(clips))(*[r.value for r in requests]), c.c_size_t(len(clips)), results)
                return [read(P(p)) for p in results]
            finally:
                for r in requests:
                    lib.audiocpp_request_free(r)

        told = ", ".join(f"{k}={v}" for k, v in (*session_options, *request_options))
        return Engine(runner(main), lib.audiocpp_build_version().decode(),
                      f"{CORES // callers} threads, {told or 'defaults'}" + (f", batch {batch} for a folder" if batch and native else ""),
                      long=runner(main, request_options), many=in_batches(batched, batch) if batch and native else None,
                      caller=lambda i: runner(open_session()) if i else runner(main))
    return load


# sherpa-onnx

def sherpa(make, batch=8):
    def load(device, callers):
        import sherpa_onnx as s
        recognizer = make(s, CORES // callers)

        def batched(clips):
            streams = [recognizer.create_stream() for _ in clips]
            for stream, clip in zip(streams, clips):
                stream.accept_waveform(16000, clip)
            recognizer.decode_streams(streams)
            return [stream.result.text for stream in streams]

        def long(samples):  # as in python-api-examples/vad-with-non-streaming-asr.py
            config = s.VadModelConfig()
            config.silero_vad.model = str(MORE / "models/silero/silero_vad.onnx")
            config.silero_vad.min_silence_duration = 0.25
            config.silero_vad.max_speech_duration = 30
            config.sample_rate = 16000
            detector, window = s.VoiceActivityDetector(config, buffer_size_in_seconds=100), config.silero_vad.window_size
            parts = []
            for i in range(0, len(samples), window):
                detector.accept_waveform(samples[i:i + window])
                while not detector.empty():
                    parts.append(np.array(detector.front.samples, dtype=np.float32))
                    detector.pop()
            detector.flush()
            while not detector.empty():
                parts.append(np.array(detector.front.samples, dtype=np.float32))
                detector.pop()
            return " ".join(in_batches(batched, batch)(parts))

        return Engine(lambda samples: batched([samples])[0], s.__version__,
                      f"int8, {CORES // callers} threads, Silero VAD for long, decode_streams of {batch}",
                      long=long, many=in_batches(batched, batch))
    return load


def sherpa_parakeet(s, threads):
    folder = ROOT / "target/runtimes/models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    pick = lambda stem: str(next(folder.glob(f"{stem}*.onnx")))
    return s.OfflineRecognizer.from_transducer(
        encoder=pick("encoder"), decoder=pick("decoder"), joiner=pick("joiner"), tokens=str(folder / "tokens.txt"),
        model_type="nemo_transducer", num_threads=threads, decoding_method="greedy_search")


def sherpa_cohere(name):
    folder = FILES / "cohere" / name
    return lambda s, threads: s.OfflineRecognizer.from_cohere_transcribe(
        encoder=str(folder / "encoder.onnx"), decoder=str(folder / "decoder.onnx"), tokens=str(folder / "tokens.txt"),
        language="en", num_threads=threads)


# ONNX Runtime through onnx-asr

def onnx_asr(batch=8):
    def load(device, callers):
        import onnx_asr as o
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = CORES // callers
        if device == "cuda":
            ort.preload_dlls()  # CUDA 13 from the packages of onnxruntime-gpu[cuda,cudnn]
        providers = ["CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"]
        folder, kind = (MORE / "models/v3-onnx-fp16", "fp16") if device == "cuda" else (FILES / "onnx", "int8")
        model = o.load_model("nemo-parakeet-tdt-0.6b-v3", path=folder, quantization=kind, providers=providers, sess_options=options)
        for part in vars(model.asr).values():  # ONNX Runtime goes to the CPU without an error
            if isinstance(part, ort.InferenceSession) and "encoder" in str(part._model_path) and part.get_providers()[0] != providers[0]:
                raise RuntimeError(f"ONNX Runtime uses {part.get_providers()}")
        detector = o.load_vad("silero", providers=["CPUExecutionProvider"])
        cut = model.with_vad(detector, max_speech_duration_s=30)
        return Engine(lambda samples: model.recognize(samples, sample_rate=16000),
                      f"{ort.__version__}, onnx-asr {version("onnx-asr")}",
                      f"{kind}, {CORES // callers} threads, Silero VAD to 30 s, batch {batch}",
                      long=lambda samples: " ".join(p.text for p in cut.recognize(samples, sample_rate=16000, batch_size=batch)),
                      many=in_batches(lambda clips: model.recognize(clips, sample_rate=16000), batch))
    return load


# NVIDIA NeMo (PyTorch)

def nemo(file, batch=32, attention="full", chunk=0):
    def load(device, callers):
        import logging
        import nemo as package
        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.utils import logging as nemo_log
        nemo_log.setLevel(logging.ERROR)
        torch.set_num_threads(CORES // callers)
        model = ASRModel.restore_from(str(MORE / "models" / file), map_location=device).eval()
        if device == "cuda":
            model.to(torch.bfloat16)  # as nemo_asr/run_eval.py of the Open ASR Leaderboard
        model.cfg.decoding.strategy = "greedy_batch"
        model.change_decoding_strategy(model.cfg.decoding, verbose=False)
        if attention == "local":  # "For long audio", docs.nvidia.com/nemo/speech/3.0.0/asr/inference.html
            model.change_attention_model("rel_pos_local_attn", [128, 128])
            model.change_subsampling_conv_chunking_factor(1)

        def batched(clips):
            with torch.inference_mode():
                return [h.text for h in model.transcribe(clips, batch_size=batch, verbose=False)]

        def long(samples):
            size = int(chunk * 16000) or len(samples)
            return " ".join(batched([samples[i:i + size] for i in range(0, len(samples), size)]))

        return Engine(lambda samples: batched([samples])[0], f"{package.__version__}, PyTorch {torch.__version__}",
                      f"{'bf16' if device == 'cuda' else 'f32'}, greedy_batch, batch {batch}, {attention} attention"
                      + (f", {chunk} s chunks" if chunk else ""), long=long, many=in_batches(batched, batch))
    return load


# NVIDIA NeMo-Speech.cpp, through its C API

def nemo_speech(batch=0):
    def structure(*fields):
        class Config(c.Structure):
            _fields_ = [("size", c.c_size_t), *fields]
        return Config

    P, S, I = c.c_void_p, c.c_char_p, c.c_int32

    def load(device, callers):
        root = MORE / f"dl/nemo-speech-{'cuda' if device == 'cuda' else 'cpu'}/x"
        dll = next(root.rglob("nemo_speech_asr_c*.dll"))
        os.environ["PATH"] = f"{dll.parent}{os.pathsep}{os.environ['PATH']}"
        os.add_dll_directory(str(dll.parent))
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
        lanes = max(batch, callers)
        where = Where(c.sizeof(Where), 0 if device == "cuda" else -1)
        model = Model(c.sizeof(Model), os.fsencode(MORE / "models/v3-nemo/parakeet-tdt-0.6b-v3.q8_0.gguf"), None)
        batching = Batching(c.sizeof(Batching), True, lanes, 5000, 2048, 20000, lanes)
        config = Config(size=c.sizeof(Config), backend=c.addressof(where), model=c.addressof(model),
                        batching=c.addressof(batching) if lanes > 1 else None)
        handle = P()
        if lib.nemo_speech_asr_create(c.byref(config), c.byref(handle)):
            raise RuntimeError(lib.nemo_speech_asr_last_error().decode())

        def one(samples):
            result = P()
            if lib.nemo_speech_asr_recognize_f32(handle, None, samples.ctypes.data, len(samples), 16000, c.byref(result)):
                raise RuntimeError(lib.nemo_speech_asr_last_error().decode())
            text = lib.nemo_speech_asr_result_transcript(result, 0).decode()
            lib.nemo_speech_asr_result_destroy(result)
            return text

        return Engine(one, lib.nemo_speech_asr_version().decode(), f"Q8_0, one pass, dynamic batches of up to {lanes}",
                      many=in_threads(one, lanes))
    return load


# wavo, through its server

def wavo(model, told=True):
    def load(device, callers):
        import io
        import wave
        exe = next((MORE / "dl/wavo/x").rglob("wavo.exe"))
        with socket.socket() as free:  # never the server of an earlier run
            free.bind(("127.0.0.1", 0))
            port = str(free.getsockname()[1])
        server = subprocess.Popen([str(exe), "serve", model, "--port", port, "--backend", "gpu" if device == "cuda" else "cpu"],
                                  stdout=subprocess.DEVNULL, env=os.environ | {"HF_HOME": str(MORE / "models/wavo-hf")})
        atexit.register(server.kill)  # also when a run fails

        def one(samples):
            wav = io.BytesIO()
            with wave.open(wav, "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
                w.writeframes((samples * 32767).astype(np.int16).tobytes())
            edge = "arena-boundary"
            field_of = lambda name, value: f"--{edge}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            body = (field_of("model", "whisper-1") + (field_of("language", "en") if told else "") + f"--{edge}\r\nContent-Disposition: form-data; "
                    "name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode() + wav.getvalue() + f"\r\n--{edge}--\r\n".encode()
            request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=body,
                                             headers={"Content-Type": f"multipart/form-data; boundary={edge}"})
            with urllib.request.urlopen(request, timeout=300) as r:
                return json.loads(r.read())["text"]

        for _ in range(600):
            if server.poll() is not None:
                raise RuntimeError("wavo ended")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
                break
            except OSError:
                time.sleep(0.05)
        return Engine(one, "0.10.0", f"Q8_0, its server, {'Vulkan' if device == 'cuda' else 'CPU'}, defaults (no beams)",
                      close=server.kill, pid=server.pid)
    return load


# Hugging Face Transformers

def hf_whisper(repo, batch=24, beam=5):
    """The pipeline of insanely-fast-whisper: 30 s chunks with overlap, a batch of 24, half precision, SDPA."""
    def load(device, callers):
        import torch
        import transformers as h
        torch.set_num_threads(CORES // callers)
        half = torch.float16 if device == "cuda" else torch.float32
        pipe = h.pipeline("automatic-speech-recognition", model=repo, dtype=half, device=device,
                          model_kwargs={"attn_implementation": "sdpa"})
        options = {"num_beams": beam} | ({} if repo.endswith(".en") else {"language": "en", "task": "transcribe"})
        run = lambda x, **more: pipe(x, generate_kwargs=options, **more)
        raw = lambda samples: {"raw": samples, "sampling_rate": 16000}
        return Engine(lambda samples: run(raw(samples), return_timestamps=len(samples) > 480000)["text"],
                      f"{h.__version__}, PyTorch {torch.__version__}", f"{'f16' if device == 'cuda' else 'f32'}, SDPA, beam {beam}, batch {batch}, 30 s chunks",
                      long=lambda samples: run(raw(samples), chunk_length_s=30, batch_size=batch, return_timestamps=True)["text"],
                      many=in_batches(lambda clips: [r["text"] for r in run([raw(x) for x in clips], chunk_length_s=30, batch_size=batch)], batch * 4))
    return load


def hf_cohere(folder, batch=16):
    def load(device, callers):
        import torch
        import transformers as h
        path = str(MORE / "models" / folder)
        processor = h.AutoProcessor.from_pretrained(path)
        model = h.AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()

        @torch.inference_mode()
        def batched(clips):
            inputs = processor.apply_transcription_request(clips, language="en")
            index = inputs.pop("audio_chunk_index")
            inputs = inputs.to(device, dtype=model.dtype)
            rows = []
            for i in range(0, len(index), batch):  # a long recording is many rows: one batch at a time
                part = {k: v[i:i + batch] for k, v in inputs.items()}
                rows += processor.batch_decode(model.generate(**part, max_new_tokens=448), skip_special_tokens=True)
            texts = [""] * len(clips)
            for (clip, _), text in zip(index, rows):
                texts[clip] = f"{texts[clip]} {text}".strip()
            return texts

        return Engine(lambda samples: batched([samples])[0], f"{h.__version__}, PyTorch {torch.__version__}",
                      f"{model.dtype}, greedy, batch {batch}, its own cuts at quiet points to 35 s", many=in_batches(batched, batch))
    return load


V3, UNIFIED = "models/parakeet-tdt-0.6b-v3", "models/parakeet-unified-en-0.6b-q8_0"
V3_AUDIO = MORE / "models/audio-v3/Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf"
CPU, GPU, BOTH = ("cpu",), ("cuda",), ("cpu", "cuda")
# model/engine:variant -> (Python environment, devices, loader)
ENGINES = {
    "v3/trit": ("base", BOTH, trit("parakeet-tdt-0.6b-v3")),
    "v3/trit:threads4": ("base", BOTH, trit("parakeet-tdt-0.6b-v3", threads=4)),
    "redux/trit": ("base", BOTH, trit("parakeet-redux")),
    "v3/audio.cpp:full": ("base", BOTH, audio_cpp(V3_AUDIO, "parakeet_tdt", 16)),
    "v3/audio.cpp:long_form": ("base", BOTH, audio_cpp(V3_AUDIO, "parakeet_tdt", 16, [("offline_mode", "long_form")])),
    "v3/audio.cpp:long_form30": ("base", BOTH, audio_cpp(V3_AUDIO, "parakeet_tdt", 16, [
        ("offline_mode", "long_form"), ("audio_chunk_duration_sec", "30"), ("left_context_sec", "4"), ("right_context_sec", "4")])),
    "v3/transcribe.cpp:pass": ("tcpp", BOTH, transcribe_cpp(V3 + "-q8_0", 16)),
    "v3/transcribe.cpp:vad": ("tcpp", BOTH, transcribe_cpp(V3 + "-q8_0", 16, True)),
    "v3/parakeet.cpp:pass": ("base", BOTH, parakeet_cpp(FILES / "p.gguf")),
    "v3/parakeet.cpp:vad": ("base", BOTH, parakeet_cpp(FILES / "p.gguf", vad=True)),
    "v3/sherpa-onnx": ("base", CPU, sherpa(sherpa_parakeet)),
    "v3/onnx-asr": ("ort", BOTH, onnx_asr()),
    "v3/nemo:full": ("torch", BOTH, nemo("v3-nemo/parakeet-tdt-0.6b-v3.nemo")),
    "v3/nemo:batch128": ("torch", GPU, nemo("v3-nemo/parakeet-tdt-0.6b-v3.nemo", batch=128)),
    "v3/nemo:local": ("torch", BOTH, nemo("v3-nemo/parakeet-tdt-0.6b-v3.nemo", attention="local")),
    "v3/nemo:chunk30": ("torch", BOTH, nemo("v3-nemo/parakeet-tdt-0.6b-v3.nemo", chunk=30)),
    "v3/nemo-speech.cpp": ("base", BOTH, nemo_speech(16)),
    "v3/wavo": ("base", BOTH, wavo("parakeet-v3", told=False)),  # it cannot be told a language
    "unified/trit": ("base", BOTH, trit("parakeet-unified-en-0.6b-q8_0")),
    "unified/transcribe.cpp:pass": ("tcpp", BOTH, transcribe_cpp(UNIFIED, 16)),
    "unified/transcribe.cpp:vad": ("tcpp", BOTH, transcribe_cpp(UNIFIED, 16, True)),
    "unified/nemo:full": ("torch", BOTH, nemo("unified-nemo/parakeet-unified-en-0.6b.nemo")),
    "unified/nemo:local": ("torch", BOTH, nemo("unified-nemo/parakeet-unified-en-0.6b.nemo", attention="local")),
    "unified/nemo:chunk30": ("torch", BOTH, nemo("unified-nemo/parakeet-unified-en-0.6b.nemo", chunk=30)),
}
for size, folder, audio_family in [("2b", "models/cohere-transcribe-2.0-q8_0", "audio-2b/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf"),
                                   ("nano", "target/arena/cohere/trit-nano", "audio-nano/Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf")]:
    ENGINES |= {
        f"cohere-{size}/trit": ("base", BOTH, trit(folder)),
        f"cohere-{size}/transcribe.cpp:pass": ("tcpp", BOTH, transcribe_cpp(folder, 16)),
        f"cohere-{size}/transcribe.cpp:vad": ("tcpp", BOTH, transcribe_cpp(folder, 16, True)),
        f"cohere-{size}/audio.cpp": ("base", BOTH, audio_cpp(FILES / "cohere" / audio_family, "cohere_asr2", 16)),
        f"cohere-{size}/sherpa-onnx": ("base", CPU, sherpa(sherpa_cohere("sherpa-2b" if size == "2b" else "sherpa-nano-sak"))),
        f"cohere-{size}/wavo": ("base", BOTH, wavo("cohere-v2" if size == "2b" else "cohere-v2-nano")),
        f"cohere-{size}/transformers": ("torch", BOTH, hf_cohere(f"cohere-{size}-hf")),
    }
for size, name, repo in [("turbo", "large-v3-turbo", "openai/whisper-large-v3-turbo"), ("small.en", "small.en", "openai/whisper-small.en"),
                         ("medium.en", "medium.en", "openai/whisper-medium.en")]:
    gguf, ct2, ggml = f"models/whisper-{name}-q8_0", f"fw-{size}", f"ggml-{name}-q8_0.bin"
    ENGINES |= {
        f"{size}/trit": ("base", BOTH, trit(f"whisper-{name}-q8_0")),
        f"{size}/trit:threads4": ("base", BOTH, trit(f"whisper-{name}-q8_0", threads=4)),
        f"{size}/trit:greedy": ("base", BOTH, trit(f"whisper-{name}-q8_0", beam=1)),
        f"{size}/faster-whisper": ("base", BOTH, faster_whisper(ct2)),
        **{f"{size}/faster-whisper:batch{b}": ("base", BOTH, faster_whisper(ct2, batch=b)) for b in (8, 16, 32)},
        f"{size}/faster-whisper:batch16-int8": ("base", GPU, faster_whisper(ct2, batch=16, kind="int8_float16")),
        f"{size}/faster-whisper:batch16-greedy": ("base", BOTH, faster_whisper(ct2, beam=1, batch=16)),
        f"{size}/whisperx": ("whisperx", BOTH, whisperx(ct2)),
        f"{size}/whisper.cpp": ("base", BOTH, whisper_cpp(ggml)),
        f"{size}/whisper.cpp:vad": ("base", BOTH, whisper_cpp(ggml, vad=True)),
        f"{size}/whisper.cpp:p4": ("base", BOTH, whisper_cpp(ggml, processors=4)),
        f"{size}/transcribe.cpp:pass": ("tcpp", BOTH, transcribe_cpp(gguf, 16)),
        f"{size}/transcribe.cpp:vad": ("tcpp", BOTH, transcribe_cpp(gguf, 16, True)),
        f"{size}/wavo": ("base", BOTH, wavo(f"whisper-{size}")),
        f"{size}/transformers": ("torch", GPU, hf_whisper(repo)),
        f"{size}/transformers:greedy": ("torch", GPU, hf_whisper(repo, beam=1)),
    }
