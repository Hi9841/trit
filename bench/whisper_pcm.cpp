// Keep whisper.cpp's version-dependent parameter structures on the C++ side.
#include "whisper.h"
#include <string>

extern "C" __declspec(dllexport) const char *version_string() {
    return whisper_version();
}

extern "C" __declspec(dllexport) whisper_context *open_model(const char *path) {
    auto config = whisper_context_default_params();
    config.use_gpu = false;
    return whisper_init_from_file_with_params(path, config);
}

extern "C" __declspec(dllexport) void close_model(whisper_context *ctx) {
    whisper_free(ctx);
}

extern "C" __declspec(dllexport) const char *recognize(whisper_context *ctx, const float *pcm,
                                                       int count, int threads) {
    auto options = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    options.n_threads = threads;
    options.beam_search.beam_size = 5;
    options.no_context = true;
    options.no_timestamps = true;
    options.print_progress = options.print_realtime = options.print_timestamps = false;
    options.language = "en";
    if (whisper_full(ctx, options, pcm, count)) return nullptr;
    static thread_local std::string result;
    result.clear();
    for (int i = 0; i < whisper_full_n_segments(ctx); ++i) {
        result += whisper_full_get_segment_text(ctx, i);
    }
    return result.c_str();
}
