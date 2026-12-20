"""Offline PCM adapters for whisper.cpp, parakeet.cpp and audio.cpp."""

import ctypes as c
import os


P, S, I = c.c_void_p, c.c_char_p, c.c_int


def bind(lib, name, result, *params):
    f = getattr(lib, name)
    f.argtypes, f.restype = params, result
    return f


def whisper(library, model, threads):
    lib = c.CDLL(str(library.resolve()))
    if bind(lib, "version_string", S)() not in (b"1.9.6", b"1.9.6-dev"):
        raise RuntimeError("Expected whisper.cpp 1.9.6")
    ctx = bind(lib, "open_model", P, S)(os.fsencode(model))
    if not ctx:
        raise RuntimeError("whisper.cpp load failed")
    run = bind(lib, "recognize", S, P, P, I, I)

    def recognize(samples):
        text = run(ctx, samples.ctypes.data, len(samples), threads)
        if text is None:
            raise RuntimeError("whisper.cpp inference failed")
        return text.decode().strip()

    return recognize, lambda: bind(lib, "close_model", None, P)(ctx)


def parakeet(library, model):
    lib = c.CDLL(str(library.resolve()))
    load = bind(lib, "parakeet_capi_load", P, S)
    run = bind(lib, "parakeet_capi_transcribe_pcm", P, P, P, I, I, I)
    free = bind(lib, "parakeet_capi_free_string", None, P)
    ctx = load(os.fsencode(model))
    if not ctx:
        raise RuntimeError(bind(lib, "parakeet_capi_load_error", S)())

    def recognize(samples):
        result = run(ctx, samples.ctypes.data, len(samples), 16000, 2)
        if not result:
            raise RuntimeError(bind(lib, "parakeet_capi_last_error", S, P)(ctx))
        try:
            return c.string_at(result).decode()
        finally:
            free(result)

    return recognize, lambda: bind(lib, "parakeet_capi_free", None, P)(ctx)


class Backend(c.Structure):
    _fields_ = [("backend", S), ("device", I), ("threads", I)]


def audio(library, model, threads, device="cpu", family=b"parakeet_tdt", language=None):
    lib = c.CDLL(str(library.resolve()))

    def api(name, *params, result=I):
        return bind(lib, "audiocpp_" + name, result, *params)

    error = api("last_error", result=S)

    def check(status):
        if status:
            raise RuntimeError(error())

    registry, net, session = P(), P(), P()
    check(api("registry_create", S, P)(None, c.byref(registry)))

    def close():
        for name, handle in [("session", session), ("model", net), ("registry", registry)]:
            if handle:
                api(name + "_free", P, result=None)(handle)

    try:
        config = (S * 4)(family, None, None, None)
        check(api("model_load", P, S, P, P, P)(registry, os.fsencode(model), config, None, c.byref(net)))
        backend = Backend(device.encode(), 0, threads)
        check(api("session_create", P, S, S, P, P, P)(
            net, b"asr", b"offline", c.byref(backend), None, c.byref(session)))
        actual = S()
        check(api("session_backend", P, P, P, P, P)(session, c.byref(actual), None, None, None))
        if actual.value != backend.backend:
            raise RuntimeError(f"Expected {device}, received {actual.value}")
    except Exception:
        close()
        raise
    create = api("request_create", result=P)
    set_audio = api("request_set_audio", P, P, c.c_size_t, I, I)
    set_option = api("request_set_option", P, S, S)
    run = api("session_run", P, P, P)
    text = api("result_text", P, P, P)
    free_result = api("result_free", P, result=None)
    free_request = api("request_free", P, result=None)

    def recognize(samples):
        req, result, output = create(), P(), S()
        if not req:
            raise RuntimeError(error())
        try:
            if language is not None:
                check(set_option(req, b"language", language))
            check(set_audio(req, samples.ctypes.data, len(samples), 16000, 1))
            check(run(session, req, c.byref(result)))
            check(text(result, c.byref(output), None))
            return (output.value or b"").decode()
        finally:
            if result:
                free_result(result)
            free_request(req)

    return recognize, close


def transcribe_cpp(model, threads, device="cpu", language="en"):
    import transcribe_cpp as tcpp

    net = tcpp.Model(str(model), backend=device)
    try:
        session = net.session(n_threads=threads)
    except Exception:
        net.close()
        raise

    def close():
        session.close()
        net.close()

    def recognize(samples):
        return session.run(samples, language=language).text

    return recognize, close
