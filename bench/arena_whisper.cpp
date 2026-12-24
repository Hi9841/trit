// whisper.cpp for bench/arena.py: Whisper and Parakeet, the GPU, long recordings, a voice activity detector, several
// processors, and one state for each thread. The parameter structures stay on the C++ side.
#include "ggml-backend.h"
#include "parakeet.h"
#include "parakeet.h"
#include "parakeet.h"
#include "whisper.h"
#include <string>
#define API extern "C" __declspec(dllexport)

API const char *version() { return whisper_version(); }

// `folder`: where the backends are (the release builds load them at run time).
API whisper_context *open_model(const char *path, const char *folder, int gpu) {
    if (!ggml_backend_dev_count()) ggml_backend_load_all_from_path(folder);
    auto config = whisper_context_default_params(); // flash attention is on by default
    config.use_gpu = gpu != 0;
    return whisper_init_from_file_with_params(path, config);
}

API whisper_state *open_state(whisper_context *ctx) { return whisper_init_state(ctx); }

// `state`: null for the state of the context. `long_audio`: with timestamps, because whisper.cpp
// places its next window by them.
API const char *recognize(whisper_context *ctx, whisper_state *state, const float *pcm, int count, int threads,
                          int beam, int long_audio, const char *vad_model, int processors) {
    auto o = whisper_full_default_params(beam > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    o.n_threads = threads;
    o.beam_search.beam_size = beam;
    o.no_timestamps = !long_audio;
    o.print_progress = o.print_realtime = o.print_timestamps = false;
    o.language = "en";
    o.vad = vad_model != nullptr;
    o.vad_model_path = vad_model;
    int failed = state            ? whisper_full_with_state(ctx, state, o, pcm, count)
                 : processors > 1 ? whisper_full_parallel(ctx, o, pcm, count, processors)
                                  : whisper_full(ctx, o, pcm, count);
    if (failed) return nullptr;
    static thread_local std::string text;
    text.clear();
    int n = state ? whisper_full_n_segments_from_state(state) : whisper_full_n_segments(ctx);
    for (int i = 0; i < n; ++i)
        text += state ? whisper_full_get_segment_text_from_state(state, i) : whisper_full_get_segment_text(ctx, i);
    return text.c_str();
}

API parakeet_context *parakeet_open(const char *path, const char *folder, int gpu) {
    if (!ggml_backend_dev_count()) ggml_backend_load_all_from_path(folder);
    auto config = parakeet_context_default_params();
    config.use_gpu = gpu != 0;
    return parakeet_init_from_file_with_params(path, config);
}

API const char *parakeet_recognize(parakeet_context *ctx, const float *pcm, int count, int threads) {
    auto o = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
    o.n_threads = threads;
    if (parakeet_full(ctx, o, pcm, count)) return nullptr;
    static thread_local std::string text;
    text.clear();
    for (int i = 0; i < parakeet_full_n_segments(ctx); ++i) text += parakeet_full_get_segment_text(ctx, i);
    return text.c_str();
}

API parakeet_context *parakeet_open(const char *path, const char *folder, int gpu) {
    if (!ggml_backend_dev_count()) ggml_backend_load_all_from_path(folder);
    auto config = parakeet_context_default_params();
    config.use_gpu = gpu != 0;
    return parakeet_init_from_file_with_params(path, config);
}

API const char *parakeet_recognize(parakeet_context *ctx, const float *pcm, int count, int threads) {
    auto o = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
    o.n_threads = threads;
    if (parakeet_full(ctx, o, pcm, count)) return nullptr;
    static thread_local std::string text;
    text.clear();
    for (int i = 0; i < parakeet_full_n_segments(ctx); ++i) text += parakeet_full_get_segment_text(ctx, i);
    return text.c_str();
}

API parakeet_context *parakeet_open(const char *path, const char *folder, int gpu) {
    if (!ggml_backend_dev_count()) ggml_backend_load_all_from_path(folder);
    auto config = parakeet_context_default_params();
    config.use_gpu = gpu != 0;
    return parakeet_init_from_file_with_params(path, config);
}

API const char *parakeet_recognize(parakeet_context *ctx, const float *pcm, int count, int threads) {
    auto o = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
    o.n_threads = threads;
    if (parakeet_full(ctx, o, pcm, count)) return nullptr;
    static thread_local std::string text;
    text.clear();
    for (int i = 0; i < parakeet_full_n_segments(ctx); ++i) text += parakeet_full_get_segment_text(ctx, i);
    return text.c_str();
}
