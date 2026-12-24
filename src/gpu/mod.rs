//! Matrix products on a GPU, through wgpu (DX12, Vulkan, or Metal).
//! Weights are uploaded once at load. A single product uploads the
//! activation, runs one tiled product, and reads the result back.
//! The Parakeet encoder keeps the whole conformer on the device.
//!
//! `Gpu::get` keeps one device for the process. `TRIT_DEVICE=gpu` fails
//! the load when the machine has no adapter. `auto` uses the CPU then.
//! A device error does not panic. The caller runs that call on the CPU.

use crate::cpu::buf::Buf;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

#[cfg(not(target_vendor = "apple"))]
pub(crate) mod audio_encoder;
#[cfg(not(target_vendor = "apple"))]
mod cache;
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod cohere_v2;
#[cfg(not(target_vendor = "apple"))]
mod cohere_weights;
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod cuda;
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod dxil;
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod encoder;
#[cfg(target_vendor = "apple")]
pub(crate) mod metal;
#[cfg(target_vendor = "apple")]
pub(crate) use metal::{audio_encoder, fastconformer as encoder};
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod host;
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod int8_dot;
#[cfg(test)]
mod metal_guards;
#[cfg(not(target_vendor = "apple"))]
mod ops;
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod product;
#[cfg(not(target_vendor = "apple"))]
mod transducer;
#[cfg(not(target_vendor = "apple"))]
pub(crate) mod whisper_decoder;

/// A dense product with fewer rows stays on the CPU: a decoder step has 1
/// to 16 rows, and the trip to the GPU costs more than the CPU product.
pub(crate) const MIN_ROWS: usize = 48;

#[derive(Clone, Copy)]
pub(crate) enum Upload {
    AtLoad,
    BeforeProduct,
}

static LOGGED_FALLBACK: AtomicBool = AtomicBool::new(false);
/// GPU calls that failed one after the other.
static FAILURES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// After this many failures in sequence the GPU stays off: each more try
/// would cost its time and then the time of the CPU run.
pub(crate) const MAX_FAILURES: u32 = 3;

thread_local! {
    static HOST_PRODUCTS: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn use_host_products(host: bool) -> bool {
    HOST_PRODUCTS.with(|flag| flag.replace(host))
}

fn host_products() -> bool {
    HOST_PRODUCTS.with(|flag| flag.get())
}

/// Whether calls still try the GPU.
fn usable() -> bool {
    FAILURES.load(Ordering::Relaxed) < MAX_FAILURES
}

/// The fallback protocol of every GPU call: runs `work` while calls still
/// try the GPU, and gives its result, or `None` after a failure (logged and
/// counted: 3 in sequence turn the GPU off), so the caller runs the CPU.
#[inline(always)]
pub(crate) fn try_run<T>(work: impl FnOnce() -> Result<T, String>) -> Option<T> {
    if !usable() {
        return None;
    }
    match work() {
        Ok(value) => {
            worked();
            Some(value)
        }
        Err(error) => {
            failed(&error);
            None
        }
    }
}

/// `try_run` for one product: none while the caller runs its products on
/// the CPU (`use_host_products`).
#[inline(always)]
pub(crate) fn try_product<T>(work: impl FnOnce() -> Result<T, String>) -> Option<T> {
    if host_products() {
        return None;
    }
    try_run(work)
}

fn failed(error: &str) {
    log_fallback(error);
    if FAILURES.fetch_add(1, Ordering::Relaxed) + 1 == MAX_FAILURES {
        crate::log(&format!(
            "the GPU failed {MAX_FAILURES} times. All later calls use the CPU."
        ));
    }
}

fn worked() {
    let mut cur = FAILURES.load(Ordering::Relaxed);
    while cur > 0 && cur < MAX_FAILURES {
        match FAILURES.compare_exchange_weak(cur, 0, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

/// Log the first GPU failure. Later failures stay quiet.
pub(crate) fn log_fallback(error: &str) {
    if !LOGGED_FALLBACK.swap(true, Ordering::Relaxed) {
        crate::log(&format!("GPU failed ({error}). This call uses the CPU."));
    }
}

#[cfg(test)]
static TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[cfg(test)]
pub(crate) fn test_lock() -> parking_lot::MutexGuard<'static, ()> {
    TEST_LOCK.lock()
}

#[cfg(all(test, not(target_vendor = "apple")))]
pub(crate) fn reset_failures_for_test() {
    FAILURES.store(0, Ordering::SeqCst);
}

#[cfg(all(test, not(target_vendor = "apple")))]
pub(crate) fn failures_for_test() -> u32 {
    FAILURES.load(Ordering::SeqCst)
}

#[cfg(target_vendor = "apple")]
mod apple_imp {
    use super::{host_products, usable, Buf, OnceLock, Upload};

    /// Process-wide Apple Silicon Metal GPU device.
    #[derive(Debug)]
    pub struct Gpu {
        inner: &'static super::metal::MetalGpu,
    }

    impl Gpu {
        /// Returns the shared Metal GPU, or an error when Apple Silicon Metal is unavailable.
        pub fn get() -> Result<&'static Gpu, String> {
            static APPLE_GPU: OnceLock<Gpu> = OnceLock::new();
            let inner = super::metal::MetalGpu::get()?;
            Ok(APPLE_GPU.get_or_init(|| Gpu { inner }))
        }

        /// Adapter name and active Metal kernel tier (`trit doctor`).
        pub fn path(&self) -> &str {
            self.inner.path()
        }

        /// Apple Silicon Metal always runs matrix products with `f16` inputs/weights.
        pub fn shader_f16(&self) -> bool {
            true
        }

        /// Native Metal `int8` matrix-unit kernel is always available on Apple Silicon.
        pub(crate) fn supports_int8(&self) -> bool {
            true
        }
    }

    /// Dense weight layer uploaded once to native Apple Silicon Metal unified memory.
    #[derive(Clone, Debug)]
    pub struct Layer(super::metal::Layer);

    impl Layer {
        pub(crate) fn inner(&self) -> &super::metal::Layer {
            &self.0
        }

        /// f32 weights, row-major `[n][k]` (converted to f16 at load for Metal MMA).
        pub fn f32(
            n: usize,
            k: usize,
            weight: &[f32],
            bias: Option<&[f32]>,
            _mode: Upload,
        ) -> Result<Self, String> {
            super::metal::Layer::f32(n, k, weight, bias).map(Self)
        }

        /// f16 weights as bits, row-major `[n][k]`.
        pub fn f16_bits(
            n: usize,
            k: usize,
            bits: &[u16],
            bias: Option<&[f32]>,
            _mode: Upload,
        ) -> Result<Self, String> {
            super::metal::Layer::f16_bits(n, k, bits, bias).map(Self)
        }

        /// Signed int8 codes row-major `[n][k]` and f32 scales `[n][k / group]`.
        pub fn int8_bytes(
            n: usize,
            k: usize,
            group: usize,
            codes: &[i8],
            scales: &[f32],
            bias: Option<&[f32]>,
            _mode: Upload,
        ) -> Result<Self, String> {
            super::metal::Layer::int8_bytes(n, k, group, codes, scales, bias).map(Self)
        }

        /// Signed int8 codes packed 4 per little-endian `u32` word `[n][k / 4]` and
        /// f32 scales `[n][k / group]`.
        pub fn int8_words(
            n: usize,
            k: usize,
            group: usize,
            words: &[u32],
            scales: &[f32],
            bias: Option<&[f32]>,
            _mode: Upload,
        ) -> Result<Self, String> {
            super::metal::Layer::int8_words(n, k, group, words, scales, bias).map(Self)
        }

        /// Ternary codes packed 16 per `u32`, and f32 scales `[n][k / 128]`.
        pub fn ternary(
            n: usize,
            k: usize,
            codes: &[u32],
            scales: &[f32],
            bias: Option<&[f32]>,
        ) -> Result<Self, String> {
            super::metal::Layer::ternary(n, k, codes, scales, bias).map(Self)
        }

        pub fn forward(&self, x: &[f32], rows: usize, relu: bool) -> Result<Buf, String> {
            self.0.forward(x, rows, relu)
        }

        pub fn forward_gelu_pair(
            &self,
            second: &Self,
            x: &[f32],
            rows: usize,
        ) -> Result<Buf, String> {
            self.0.forward_gelu_pair(&second.0, x, rows)
        }
    }

    /// Whether `forward_gelu_pair` can fuse `Gelu::Exact` on the active Metal GPU.
    #[inline(always)]
    pub(crate) fn can_fuse_gelu() -> bool {
        !host_products() && usable() && Gpu::get().is_ok()
    }

    /// Does nothing before the first Metal load.
    pub fn trim() {
        super::metal::trim_if_init();
    }

    /// Total resident weight bytes held on the Metal device.
    pub fn weight_bytes() -> u64 {
        super::metal::weight_bytes()
    }
}

#[cfg(target_vendor = "apple")]
pub(crate) fn is_cuda_active() -> bool {
    false
}
#[cfg(not(target_vendor = "apple"))]
pub(crate) fn is_cuda_active() -> bool {
    Gpu::get().is_ok_and(Gpu::is_cuda)
}

#[cfg(target_vendor = "apple")]
pub(crate) use apple_imp::can_fuse_gelu;
#[cfg(target_vendor = "apple")]
pub use apple_imp::{trim, weight_bytes, Gpu, Layer};

#[cfg(not(target_vendor = "apple"))]
pub(crate) use wgpu_imp::{
    can_fuse_gelu, pop_scopes, prefer_vec4_32, push_scopes, read_buf, read_mapped, Weights,
    FLAG_RELU, TILE, VEC4_TILE, VEC4_TILE_32,
};
#[cfg(not(target_vendor = "apple"))]
use wgpu_imp::pipeline_many;
#[cfg(all(test, not(target_vendor = "apple")))]
use wgpu_imp::{gpu_required, test_gpu};
#[cfg(not(target_vendor = "apple"))]
pub use wgpu_imp::{trim, weight_bytes, Gpu, Layer};

#[cfg(feature = "dxil-gen")]
pub(super) fn dxil_catalog() -> Vec<(&'static str, String)> {
    use wgpu_imp::{wgsl_basic_gemm, wgsl_tiled_gemm, wgsl_tiled_vec4, GemmFmt, Vec4Fmt};
    let mut out: Vec<(&'static str, String)> = vec![
        ("gemm", include_str!("ternary.wgsl").to_string()),
        ("gemm", include_str!("tiled_ternary.wgsl").to_string()),
        ("quantize", include_str!("quantize_group128.wgsl").to_string()),
        ("gelu_exact", include_str!("gelu_exact.wgsl").to_string()),
        ("gemm", wgsl_basic_gemm(false)),
        ("gemm", wgsl_basic_gemm(true)),
        ("gemm", wgsl_tiled_gemm(GemmFmt::F32)),
        ("gemm", wgsl_tiled_gemm(GemmFmt::F16)),
        ("gemm", wgsl_tiled_gemm(GemmFmt::F16Unpack)),
        ("quantize_int8", include_str!("shaders/quantize_int8.wgsl").to_string()),
        ("gemm_int8", int8_dot::Tile::source(64)),
        ("gemm_int8", int8_dot::Tile::source(32)),
        // Shared and Parakeet encoder / TDT shaders.
        ("layer_norm", include_str!("shaders/encoder/layer_norm.wgsl").to_string()),
        ("residual_scale", include_str!("shaders/encoder/residual_scale.wgsl").to_string()),
        ("apply_scale", include_str!("shaders/encoder/scale.wgsl").to_string()),
        ("silu", include_str!("shaders/encoder/silu.wgsl").to_string()),
        ("glu", include_str!("shaders/encoder/glu.wgsl").to_string()),
        ("depthwise_conv1d_bn", include_str!("shaders/encoder/depthwise_conv1d_bn.wgsl").to_string()),
        ("softmax_rows", include_str!("shaders/encoder/softmax_rows.wgsl").to_string()),
        ("rel_pos_scores", include_str!("shaders/encoder/rel_pos_scores.wgsl").to_string()),
        ("attn_weighted_sum", include_str!("shaders/encoder/attn_weighted_sum.wgsl").to_string()),
        ("split_qkv", include_str!("shaders/encoder/split_qkv.wgsl").to_string()),
        ("split_heads", include_str!("shaders/encoder/split_heads.wgsl").to_string()),
        ("conv_columns", include_str!("shaders/encoder/conv_columns.wgsl").to_string()),
        ("place_rows", include_str!("shaders/encoder/place_rows.wgsl").to_string()),
        ("flash_attn", include_str!("shaders/encoder/flash_attn.wgsl").to_string()),
        ("sub_conv0_relu", include_str!("shaders/encoder/sub_conv0_relu.wgsl").to_string()),
        ("sub_dw2d", include_str!("shaders/encoder/sub_dw2d.wgsl").to_string()),
        ("sub_flatten", include_str!("shaders/encoder/sub_flatten.wgsl").to_string()),
        ("rnnt_joint_batch", include_str!("shaders/encoder/rnnt_joint_batch.wgsl").to_string()),
        ("tdt_joint_argmax", include_str!("shaders/encoder/tdt_joint_argmax.wgsl").to_string()),
        ("step_update", include_str!("shaders/encoder/step_update.wgsl").to_string()),
        ("tdt_init", include_str!("shaders/encoder/tdt_init.wgsl").to_string()),
        ("tdt_lstm_fused", include_str!("shaders/encoder/tdt_lstm_fused.wgsl").to_string()),
        ("tdt_f16_gemv", include_str!("shaders/encoder/tdt_f16_gemv.wgsl").to_string()),
        // Whisper decoder shaders.
        ("gemv", include_str!("shaders/decoder/gemv_int8.wgsl").to_string()),
        ("gemv_batch", include_str!("shaders/decoder/gemv_int8_batch.wgsl").to_string()),
        ("store_kv", include_str!("shaders/decoder/store_kv.wgsl").to_string()),
        ("self_attention", include_str!("shaders/decoder/self_attention.wgsl").to_string()),
        ("cross_attention_batch", include_str!("shaders/decoder/cross_attention_batch.wgsl").to_string()),
        ("pack_f16", include_str!("shaders/decoder/pack_f16.wgsl").to_string()),
        ("top_tokens", include_str!("shaders/decoder/top_tokens.wgsl").to_string()),
    ];
    for fmt in [
        Vec4Fmt::F32,
        Vec4Fmt::F16,
        Vec4Fmt::F16Unpack,
        Vec4Fmt::Int8F32,
        Vec4Fmt::Int8F16,
    ] {
        for cols in [64usize, 32] {
            out.push(("gemm", wgsl_tiled_vec4(fmt, cols)));
        }
    }
    out.extend(cohere_v2::Ops::dxil_sources());
    out
}

#[cfg(not(target_vendor = "apple"))]
pub(crate) fn set_cache_enabled(enabled: bool) {
    cache::set_allowed(enabled);
}

#[cfg(not(target_vendor = "apple"))]
mod wgpu_imp {
    use super::{
        audio_encoder, cache, dxil,
        encoder::{self, MatKind},
        host_products, int8_dot, log_fallback,
        ops::{self, Op},
        product::Tiles,
        usable, whisper_decoder, Buf, OnceLock, Upload,
    };
    #[cfg(test)]
    use super::{test_lock, FAILURES};
    use parking_lot::{Mutex, ReentrantMutex};
    #[cfg(test)]
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{mpsc, Arc};

    pub(crate) const TILE: u32 = 16;
    /// Output tile `(BM, BN)` of the general 4x4 register-tiled shaders (any `k`).
    pub(crate) const WIDE64: (u32, u32) = (64, 64);
    /// Output tile `(BM, BN)` of the vectorized `k % 4 == 0` shaders (`32x64`, 128 threads).
    pub(crate) const VEC4_TILE: (u32, u32) = (32, 64);
    /// Output tile `(BM, BN)` of the higher-occupancy `32x32` (64-thread) shaders.
    pub(crate) const VEC4_TILE_32: (u32, u32) = (32, 32);

    /// True when the `32x32` (64-thread) GEMM tile improves GPU occupancy over
    /// `32x64` while keeping identical `BM = 32` weight VRAM traffic.
    #[inline(always)]
    pub(crate) fn prefer_vec4_32(m: u32, n: u32) -> bool {
        n.div_ceil(VEC4_TILE.1)
            .saturating_mul(m.div_ceil(VEC4_TILE.0))
            < 256
    }
    pub(crate) const FLAG_BIAS: u32 = 1;
    pub(crate) const FLAG_RELU: u32 = 2;
    /// Kept activation buffers of one size. A forward pass uses two.
    const POOL_PER_SIZE: usize = 4;
    /// Bytes of activation buffers the pool keeps. Above it the pool starts again.
    const POOL_BYTES: u64 = 256 << 20;
    /// Bytes of queued weight writes that wgpu may hold as staging buffers.
    /// Every `write_buffer` makes a staging buffer, and wgpu keeps all of them
    /// until the next submit: a load without a flush holds the whole model twice.
    const STAGED_FLUSH: u64 = 32 << 20;

    static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();

    enum GpuBackend {
        Cuda(&'static super::cuda::CudaGpu),
        Wgpu(Box<WgpuGpu>),
    }

    /// Process-wide GPU backend (native CUDA Tensor Core on `sm_80+`, else `wgpu`).
    pub struct Gpu {
        backend: GpuBackend,
    }

    impl Gpu {
        pub fn get() -> Result<&'static Gpu, String> {
            match GPU.get_or_init(Self::open) {
                Ok(gpu) => Ok(gpu),
                Err(error) => Err(error.clone()),
            }
        }

        fn open() -> Result<Self, String> {
            let backend = std::env::var("TRIT_GPU_BACKEND").unwrap_or_default();
            let require_cuda = backend.trim().eq_ignore_ascii_case("cuda");
            let force_wgpu = backend.trim().eq_ignore_ascii_case("wgpu")
                || std::env::var_os("WGPU_BACKEND").is_some_and(|v| !v.is_empty());
            if require_cuda
                || (cfg!(all(
                    target_pointer_width = "64",
                    any(windows, target_os = "linux")
                )) && !force_wgpu)
            {
                match super::cuda::CudaGpu::get() {
                    Ok(cuda) => {
                        return Ok(Self {
                            backend: GpuBackend::Cuda(cuda),
                        })
                    }
                    Err(e) if require_cuda => return Err(e),
                    Err(_) => {}
                }
            }
            Ok(Self {
                backend: GpuBackend::Wgpu(Box::new(WgpuGpu::open()?)),
            })
        }

        pub(crate) fn is_cuda(&self) -> bool {
            matches!(self.backend, GpuBackend::Cuda(_))
        }

        pub(super) fn wgpu(&self) -> &WgpuGpu {
            match &self.backend {
                GpuBackend::Wgpu(gpu) => gpu,
                GpuBackend::Cuda(_) => unreachable!("wgpu operation invoked on CUDA backend"),
            }
        }

        pub fn path(&self) -> &str {
            match &self.backend {
                GpuBackend::Cuda(cuda) => cuda.path(),
                GpuBackend::Wgpu(gpu) => &gpu.path,
            }
        }

        pub fn shader_f16(&self) -> bool {
            match &self.backend {
                GpuBackend::Cuda(_) => true,
                GpuBackend::Wgpu(gpu) => gpu.shader_f16,
            }
        }

        pub(crate) fn supports_int8(&self) -> bool {
            match &self.backend {
                GpuBackend::Cuda(_) => true,
                GpuBackend::Wgpu(gpu) => {
                    gpu.fast_int8_dot || gpu.tiled(MatKind::Int8, 64).is_some()
                }
            }
        }
    }
    #[cfg(test)]
    static SIMULATED_UPLOAD_ATTEMPTS: std::sync::atomic::AtomicU32 =
        std::sync::atomic::AtomicU32::new(0);
    /// A readback takes milliseconds. A longer wait means that the driver hangs,
    /// and the call must go to the CPU.
    const READBACK_LIMIT: std::time::Duration = std::time::Duration::from_secs(10);

    thread_local! {
        #[cfg(test)]
        static FAIL_THREAD_UPLOAD: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether `forward_gelu_pair` can fuse `Gelu::Exact` on the active GPU
    /// without charging a fallback failure when the optional pipeline is absent.
    #[inline(always)]
    pub(crate) fn can_fuse_gelu() -> bool {
        !host_products()
            && usable()
            && Gpu::get().is_ok_and(|gpu| gpu.is_cuda() || gpu.wgpu().gelu_pipeline().is_some())
    }

    /// Waits for the last submission and its callbacks, at most `READBACK_LIMIT`.
    fn wait_on(device: &wgpu::Device, what: &str) -> Result<(), String> {
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(READBACK_LIMIT),
            })
            .map(drop)
            .map_err(|error| format!("{what}: {error}"))
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct GeluParams {
        n: u32,
        stride: u32,
        zero: u32,
        _pad: u32,
    }

    type GemmEntry = Result<(wgpu::ComputePipeline, (u32, u32)), String>;

    /// One process-wide device, queue, and lazily compiled product & encoder pipelines.
    pub(super) struct WgpuGpu {
        instance: wgpu::Instance,
        device: wgpu::Device,
        queue: wgpu::Queue,
        path: String,
        shader_f16: bool,
        /// `TRIT_GPU_PROFILE` asked for per-dispatch timestamps, and the device has them.
        timestamps: bool,
        gemm_layout: wgpu::BindGroupLayout,
        ternary_layout: wgpu::BindGroupLayout,
        quantize_layout: wgpu::BindGroupLayout,
        gelu_layout: wgpu::BindGroupLayout,
        gemm_f32: OnceLock<GemmEntry>,
        gemm_f16: OnceLock<GemmEntry>,
        /// `tiled` for f32, f16 and int8 weights, with 64 and with 32 columns.
        tiled: [[OnceLock<Option<Tiled>>; 2]; 3],
        ternary: OnceLock<Result<wgpu::ComputePipeline, String>>,
        ternary_tiled: OnceLock<Option<wgpu::ComputePipeline>>,
        quantize: OnceLock<Option<wgpu::ComputePipeline>>,
        gelu_exact: OnceLock<Option<wgpu::ComputePipeline>>,
        backend: wgpu::Backend,
        shared_ln: OnceLock<Result<Op, String>>,
        shared_res: OnceLock<Result<Op, String>>,
        encoder_ops: OnceLock<Result<encoder::Ops, String>>,
        audio_encoder_ops: OnceLock<Result<audio_encoder::Ops, String>>,
        whisper_decoder_ops: OnceLock<Result<whisper_decoder::Ops, String>>,
        int8_dot_ops: OnceLock<Option<int8_dot::Ops>>,
        fast_int8_dot: bool,
        pipeline_cache: Option<(wgpu::PipelineCache, [u8; 32])>,
        cache_dirty: AtomicBool,
        dx12_caps: Option<dxil::Dx12Caps>,
        passthrough: bool,
        params: wgpu::Buffer,
        params_gelu: wgpu::Buffer,
        params_second: wgpu::Buffer,
        /// Bound when a layer has no bias. The shader does not read it.
        dummy: wgpu::Buffer,
        gate: Mutex<Pool>,
        weight_bytes: AtomicU64,
        /// Bytes written since the last flush of the queued writes.
        staged: AtomicU64,
        /// Previous upload submission so consecutive 32 MiB flushes overlap CPU
        /// reads with GPU copies instead of draining the queue every flush.
        prev_upload: Mutex<Option<wgpu::SubmissionIndex>>,
        /// Reused ping-pong staging buffers for `Upload::AtLoad` so loading
        /// hundreds of tensors does not allocate and free a staging buffer per tensor.
        upload_ring: Mutex<UploadRing>,
        has_pending_upload: AtomicBool,
    }

    const UPLOAD_SLOT_BYTES: u64 = 16 << 20;

    struct UploadSlot {
        buffer: wgpu::Buffer,
        sub: Option<wgpu::SubmissionIndex>,
        mapped: bool,
    }

    struct UploadRing {
        slots: [Option<UploadSlot>; 2],
        active: usize,
        pos: u64,
        encoder: Option<wgpu::CommandEncoder>,
    }

    impl UploadRing {
        const fn new() -> Self {
            Self {
                slots: [None, None],
                active: 0,
                pos: 0,
                encoder: None,
            }
        }

        fn ensure_slot(&mut self, device: &wgpu::Device) -> &mut UploadSlot {
            let slot = &mut self.slots[self.active];
            if slot.is_none() {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("trit-upload-ring"),
                    size: UPLOAD_SLOT_BYTES,
                    usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: true,
                });
                *slot = Some(UploadSlot {
                    buffer,
                    sub: None,
                    mapped: true,
                });
            }
            let s = slot.as_mut().unwrap();
            if !s.mapped {
                if let Some(sub) = s.sub.take() {
                    let _ = device.poll(wgpu::PollType::Wait {
                        submission_index: Some(sub),
                        timeout: Some(READBACK_LIMIT),
                    });
                }
                let (tx, rx) = mpsc::sync_channel(1);
                s.buffer.slice(..).map_async(wgpu::MapMode::Write, move |r| {
                    let _ = tx.send(r);
                });
                let _ = wait_on(device, "upload staging map");
                if rx.try_recv().ok().and_then(Result::ok).is_some() {
                    s.mapped = true;
                }
            }
            s
        }

        fn submit_active(&mut self, queue: &wgpu::Queue, has_pending: &AtomicBool) {
            let Some(encoder) = self.encoder.take() else {
                return;
            };
            if let Some(slot) = self.slots[self.active].as_mut() {
                if slot.mapped {
                    slot.buffer.unmap();
                    slot.mapped = false;
                }
                let sub = queue.submit([encoder.finish()]);
                slot.sub = Some(sub);
            } else {
                queue.submit([encoder.finish()]);
            }
            self.pos = 0;
            self.active = 1 - self.active;
            has_pending.store(false, Ordering::Release);
        }

        fn write(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            target: &wgpu::Buffer,
            data: &[u8],
            has_pending: &AtomicBool,
        ) -> bool {
            let mut offset = 0usize;
            while offset < data.len() {
                if self.pos == UPLOAD_SLOT_BYTES {
                    self.submit_active(queue, has_pending);
                }
                let room = (UPLOAD_SLOT_BYTES - self.pos) as usize;
                let chunk_len = (data.len() - offset).min(room);
                let chunk_u64 = chunk_len as u64;
                let start = self.pos;
                let ok = {
                    let slot = self.ensure_slot(device);
                    if !slot.mapped {
                        false
                    } else if let Ok(mut view) = slot
                        .buffer
                        .slice(start..start + chunk_u64)
                        .get_mapped_range_mut()
                    {
                        view.copy_from_slice(&data[offset..offset + chunk_len]);
                        true
                    } else {
                        false
                    }
                };
                if !ok {
                    return false;
                }
                let encoder = self.encoder.get_or_insert_with(|| {
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("trit-upload-batch"),
                    })
                });
                let buf = &self.slots[self.active].as_ref().unwrap().buffer;
                encoder.copy_buffer_to_buffer(buf, start, target, offset as u64, chunk_u64);
                self.pos = start + chunk_u64;
                offset += chunk_len;
                has_pending.store(true, Ordering::Release);
            }
            true
        }

        fn release(&mut self, queue: &wgpu::Queue, has_pending: &AtomicBool) {
            self.submit_active(queue, has_pending);
            self.slots = [None, None];
        }
    }

    struct Pool {
        storage: HashMap<u64, Vec<wgpu::Buffer>>,
        /// Bytes of the buffers in `storage`.
        held: u64,
        staging: Option<wgpu::Buffer>,
        staging_cap: u64,
        upload: Option<(wgpu::Buffer, Arc<AtomicBool>)>,
    }

    /// Weights of one dense or ternary layer, resident on the device.
    pub struct Layer {
        weight_bytes: u64,
        kind: Kind,
        n: u32,
        k: u32,
        bias: Option<wgpu::Buffer>,
    }

    enum Kind {
        F32(wgpu::Buffer),
        /// f16 bits, two per word, low address first.
        F16(wgpu::Buffer),
        /// Signed i8 weights packed 4 per little-endian word `[n][k / 4]`, plus
        /// f32 group scales `[n][k >> group_shift]` (`group_shift` is 5 or 7).
        Int8 {
            codes: wgpu::Buffer,
            scales: wgpu::Buffer,
            group_shift: u32,
        },
        Ternary {
            codes: wgpu::Buffer,
            scales: wgpu::Buffer,
        },
        Cuda(super::cuda::CudaLayer),
    }

    impl Kind {
        fn of_mat(&self) -> encoder::MatKind {
            match self {
                Self::F32(_) => MatKind::F32,
                Self::F16(_) => MatKind::F16,
                Self::Int8 { .. } => MatKind::Int8,
                Self::Ternary { .. } => MatKind::Ternary,
                Self::Cuda(_) => unreachable!("cuda layer passed to wgpu"),
            }
        }
    }

    /// A shader for products, and whether it multiplies in f16.
    pub(crate) struct Tiled {
        pub pipe: wgpu::ComputePipeline,
        #[cfg(test)]
        pub half: bool,
    }

    impl WgpuGpu {
        #[cfg(test)]
        pub(super) fn path(&self) -> &str {
            &self.path
        }

        pub(crate) fn timestamps(&self) -> bool {
            self.timestamps
        }

        pub(super) fn save_cache(&self) {
            if let Some((cache, key)) = &self.pipeline_cache {
                if self.cache_dirty.swap(false, Ordering::Relaxed) {
                    cache::save_vulkan_cache(cache, key);
                }
            }
        }

        pub(crate) fn gelu_pipeline(&self) -> Option<&wgpu::ComputePipeline> {
            self.gelu_exact
                .get_or_init(|| {
                    let pipeline = gelu_pipeline(self, &self.gelu_layout)?;
                    match self.backend {
                        wgpu::Backend::Vulkan | wgpu::Backend::Metal => Some(pipeline),
                        wgpu::Backend::Dx12 if self.check_gelu(&pipeline) => Some(pipeline),
                        _ => None,
                    }
                })
                .as_ref()
        }

        // DX12 startup runs before the global GPU is published. Poll this device directly.
        fn check_gelu(&self, pipeline: &wgpu::ComputePipeline) -> bool {
            let mut cases: [f32; 64] = std::array::from_fn(|i| (i as f32 - 36.) * 0.4375);
            cases[..12].copy_from_slice(&[
                0.,
                -0.,
                f32::MIN,
                f32::MAX,
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
                f32::from_bits(1),
                -f32::from_bits(1),
                1e-38,
                -1e-38,
                -13.25,
                -12.125,
            ]);
            let Ok(got) = self.run_gelu(pipeline, &cases) else {
                return false;
            };
            crate::cpu::activation::gelu(&mut cases);
            got.iter()
                .zip(cases)
                .all(|(g, c)| g.to_bits() == c.to_bits())
        }

        fn run_gelu(
            &self,
            gelu_pipe: &wgpu::ComputePipeline,
            cases: &[f32],
        ) -> Result<Buf, String> {
            let n = cases.len() as u32;
            let bytes = (cases.len() * 4) as u64;
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gelu-test"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gelu-test-staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue
                .write_buffer(&buf, 0, bytemuck::cast_slice(cases));
            let limit = self.device.limits().max_compute_workgroups_per_dimension;
            let groups = n.div_ceil(256);
            let gx = groups.min(limit);
            let gy = groups.div_ceil(gx);
            self.queue.write_buffer(
                &self.params_gelu,
                0,
                bytemuck::bytes_of(&GeluParams {
                    n,
                    stride: gx,
                    zero: 0,
                    _pad: 0,
                }),
            );
            let bind = bind_group(
                &self.device,
                &self.gelu_layout,
                "gelu-test",
                &[&buf, &self.params_gelu],
            );
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(gelu_pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            enc.copy_buffer_to_buffer(&buf, 0, &staging, 0, bytes);
            self.queue.submit([enc.finish()]);
            read_buf_on(&self.device, &staging, bytes, cases.len())
        }
        pub(crate) fn shared_ln(&self) -> Result<&Op, String> {
            let source = include_str!("shaders/encoder/layer_norm.wgsl");
            self.shared_ln
                .get_or_init(|| Op::new(self, "rrrw", source, "layer_norm"))
                .as_ref()
                .map_err(Clone::clone)
        }

        pub(crate) fn shared_res(&self) -> Result<&Op, String> {
            let source = include_str!("shaders/encoder/residual_scale.wgsl");
            self.shared_res
                .get_or_init(|| Op::new(self, "wr", source, "residual_scale"))
                .as_ref()
                .map_err(Clone::clone)
        }

        /// GELU to the bit of the CPU, where the shader of this adapter gives it.
        pub(crate) fn shared_gelu(&self) -> Result<Op, String> {
            let pipe = (self.gelu_pipeline())
                .ok_or("GPU exact GELU pipeline is unavailable on this adapter")?;
            Ok(Op::of(&self.gelu_layout, pipe, "gelu"))
        }

        pub(crate) fn encoder_ops(&self) -> Result<&encoder::Ops, String> {
            self.encoder_ops
                .get_or_init(|| encoder::Ops::build(self))
                .as_ref()
                .map_err(Clone::clone)
        }

        pub(crate) fn audio_encoder_ops(&self) -> Result<&audio_encoder::Ops, String> {
            self.audio_encoder_ops
                .get_or_init(|| audio_encoder::Ops::build(self))
                .as_ref()
                .map_err(Clone::clone)
        }

        /// The int8 products, on an adapter that is fast with them.
        pub(crate) fn int8_dot_ops(&self) -> Option<&int8_dot::Ops> {
            self.int8_dot_ops
                .get_or_init(|| {
                    if !self.fast_int8_dot {
                        return None;
                    }
                    int8_dot::Ops::build(self)
                        .inspect_err(|error| crate::log(&format!("gpu int8: {error}")))
                        .ok()
                })
                .as_ref()
        }

        pub(crate) fn whisper_decoder_ops(&self) -> Result<&whisper_decoder::Ops, String> {
            self.whisper_decoder_ops
                .get_or_init(|| whisper_decoder::Ops::build(self))
                .as_ref()
                .map_err(Clone::clone)
        }

        fn open() -> Result<Self, String> {
            let t_open = if profile_requested() {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let requested = std::env::var("WGPU_BACKEND").ok().filter(|v| !v.is_empty());
            let select = |backends: wgpu::Backends| -> Result<_, String> {
                let backends = backends & wgpu::Instance::enabled_backend_features();
                if backends.is_empty() {
                    return Err("no requested GPU backend is available".into());
                }
                let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
                descriptor.backends = backends;
                let instance = wgpu::Instance::new(descriptor);
                let adapter = match std::env::var("WGPU_ADAPTER_NAME") {
                    Ok(name) if !name.is_empty() => {
                        let needle = name.to_ascii_lowercase();
                        pollster::block_on(instance.enumerate_adapters(backends))
                            .into_iter()
                            .find(|adapter| {
                                adapter
                                    .get_info()
                                    .name
                                    .to_ascii_lowercase()
                                    .contains(&needle)
                            })
                            .ok_or_else(|| format!("no GPU adapter matching `{name}`"))?
                    }
                    _ => {
                        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                            power_preference: wgpu::PowerPreference::HighPerformance,
                            force_fallback_adapter: false,
                            compatible_surface: None,
                            apply_limit_buckets: false,
                        }))
                        .map_err(|error| format!("no GPU adapter ({error})"))?
                    }
                };
                let info = adapter.get_info();
                check_adapter_info(&info)?;
                Ok((instance, adapter, info))
            };
            let (instance, adapter, info) = if let Some(value) = requested {
                select(wgpu::Backends::from_comma_list(&value))?
            } else if cfg!(windows) {
                select(wgpu::Backends::VULKAN).or_else(|_| select(wgpu::Backends::DX12))?
            } else {
                select(wgpu::Backends::VULKAN | wgpu::Backends::METAL)?
            };
            let shader_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
            let has_pcache = adapter.features().contains(wgpu::Features::PIPELINE_CACHE);
            let passthrough = info.backend == wgpu::Backend::Dx12
                && adapter
                    .features()
                    .contains(wgpu::Features::PASSTHROUGH_SHADERS);
            let mut required = wgpu::Features::empty();
            if shader_f16 {
                required |= wgpu::Features::SHADER_F16;
            }
            if has_pcache {
                required |= wgpu::Features::PIPELINE_CACHE;
            }
            if passthrough {
                required |= wgpu::Features::PASSTHROUGH_SHADERS;
            }
            let timestamps = profile_requested()
                && adapter.features().contains(
                    wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES,
                );
            if timestamps {
                required |=
                    wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
                crate::log(&format!(
                    "gpu profile on, shared memory {} bytes",
                    adapter.limits().max_compute_workgroup_storage_size
                ));
            }
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("trit"),
                    required_features: required,
                    required_limits: adapter.limits(),
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    trace: wgpu::Trace::Off,
                }))
                .map_err(|error| format!("GPU device: {error}"))?;
            device.on_uncaptured_error(Arc::new(|error| {
                log_fallback(&error.to_string());
            }));

            let gemm_layout = ops::layout(&device, "rrwr", "trit-gemm");
            let ternary_layout = ops::layout(&device, "rrrwr", "trit-ternary");
            let quantize_layout = ops::layout(&device, "rw", "trit-quantize");
            let gelu_layout = ops::layout(&device, "w", "trit-gelu");
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-params"),
                size: 256,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let params_gelu = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-params-gelu"),
                size: 256,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let params_second = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-params-second"),
                size: 256,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let dummy = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-dummy-bias"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&dummy, 0, &[0u8; 16]);
            let float = if shader_f16 { "f16" } else { "f32" };
            let path = format!("{}, {}, {float}", info.name, backend_name(info.backend));
            let dx12_caps = dxil::dx12_caps(&adapter, &device);
            let dx12_sm64 = passthrough && dx12_caps.is_some_and(|c| c.sm64);
            let fast_int8_dot = int8_dot::accelerated(&adapter, dx12_sm64);
            let pipeline_cache = if info.backend == wgpu::Backend::Vulkan && has_pcache {
                cache::load_vulkan_cache(&device, &info, shader_f16, fast_int8_dot)
            } else {
                None
            };
            if timestamps {
                crate::log(&format!(
                    "gpu profile adapter={} backend={:?} f16={shader_f16} int8_dot={fast_int8_dot} dx12={dx12_caps:?} pcache={} passthrough={passthrough}",
                    info.name,
                    info.backend,
                    pipeline_cache.is_some()
                ));
            }
            let gpu = Self {
                instance,
                device,
                queue,
                path,
                shader_f16,
                timestamps,
                gemm_layout,
                ternary_layout,
                quantize_layout,
                gelu_layout,
                gemm_f32: OnceLock::new(),
                gemm_f16: OnceLock::new(),
                tiled: Default::default(),
                ternary: OnceLock::new(),
                ternary_tiled: OnceLock::new(),
                quantize: OnceLock::new(),
                gelu_exact: OnceLock::new(),
                backend: info.backend,
                shared_ln: OnceLock::new(),
                shared_res: OnceLock::new(),
                encoder_ops: OnceLock::new(),
                audio_encoder_ops: OnceLock::new(),
                whisper_decoder_ops: OnceLock::new(),
                int8_dot_ops: OnceLock::new(),
                fast_int8_dot,
                pipeline_cache,
                cache_dirty: AtomicBool::new(false),
                dx12_caps,
                passthrough,
                params,
                params_gelu,
                params_second,
                dummy,
                gate: Mutex::new(Pool {
                    storage: HashMap::new(),
                    held: 0,
                    staging: None,
                    staging_cap: 0,
                    upload: None,
                }),
                weight_bytes: AtomicU64::new(0),
                staged: AtomicU64::new(0),
                prev_upload: Mutex::new(None),
                upload_ring: Mutex::new(UploadRing::new()),
                has_pending_upload: AtomicBool::new(false),
            };
            if let Some(t_open) = t_open {
                crate::log(&format!(
                    "gpu open {:.1} ms",
                    t_open.elapsed().as_secs_f64() * 1000.0
                ));
            }
            Ok(gpu)
        }

        pub(crate) fn device(&self) -> &wgpu::Device {
            &self.device
        }

        pub(crate) fn queue(&self) -> &wgpu::Queue {
            &self.queue
        }

        pub(crate) fn instance(&self) -> &wgpu::Instance {
            &self.instance
        }

        pub(crate) fn dummy(&self) -> &wgpu::Buffer {
            &self.dummy
        }

        pub(crate) fn gemm_layout(&self) -> &wgpu::BindGroupLayout {
            &self.gemm_layout
        }

        pub(crate) fn ternary_layout(&self) -> &wgpu::BindGroupLayout {
            &self.ternary_layout
        }

        #[cfg(test)]
        pub(super) fn dx12_caps(&self) -> Option<dxil::Dx12Caps> {
            self.dx12_caps
        }

        fn use_f16(&self) -> bool {
            self.shader_f16
                || (self.passthrough && self.dx12_caps.is_some_and(|c| c.sm64 && c.native_f16))
        }

        pub(crate) fn gemm_f16_entry(
            &self,
        ) -> Result<&(wgpu::ComputePipeline, (u32, u32)), String> {
            self.gemm_f16
                .get_or_init(|| {
                    if self.use_f16() {
                        if let Ok(pipe) = pipeline_one(
                            self,
                            &self.gemm_layout,
                            &wgsl_tiled_gemm(GemmFmt::F16),
                            "gemm",
                            "tiled-f16",
                        ) {
                            return Ok((pipe, WIDE64));
                        }
                    }
                    match pipeline_one(
                        self,
                        &self.gemm_layout,
                        &wgsl_tiled_gemm(GemmFmt::F16Unpack),
                        "gemm",
                        "tiled-f16-unpack",
                    ) {
                        Ok(pipe) => Ok((pipe, WIDE64)),
                        Err(_) => Ok((
                            pipeline_one(
                                self,
                                &self.gemm_layout,
                                &wgsl_basic_gemm(true),
                                "gemm",
                                "gemm-f16-unpack",
                            )?,
                            (TILE, TILE),
                        )),
                    }
                })
                .as_ref()
                .map_err(Clone::clone)
        }

        /// The shader of products with `kind` weights and tiles of 32 rows and
        /// `columns` columns, 64 or 32, for rows of whole vec4.
        pub(crate) fn tiled(&self, kind: MatKind, columns: usize) -> Option<&Tiled> {
            let (which, layout, half, full) = match kind {
                MatKind::F32 => (0, &self.gemm_layout, None, Vec4Fmt::F32),
                MatKind::F16 => (1, &self.gemm_layout, Some(Vec4Fmt::F16), Vec4Fmt::F16Unpack),
                MatKind::Int8 => (
                    2,
                    &self.ternary_layout,
                    Some(Vec4Fmt::Int8F16),
                    Vec4Fmt::Int8F32,
                ),
                MatKind::Ternary => return None,
            };
            let compile = |fmt, _half| {
                let source = wgsl_tiled_vec4(fmt, columns);
                let pipe = pipeline_one(self, layout, &source, "gemm", "tiled-vec4").ok()?;
                Some(Tiled {
                    pipe,
                    #[cfg(test)]
                    half: _half,
                })
            };
            let small = usize::from(columns == 32);
            self.tiled[which][small]
                .get_or_init(|| {
                    let half = half.filter(|_| self.use_f16());
                    half.and_then(|fmt| compile(fmt, true))
                        .or_else(|| compile(full, false))
                })
                .as_ref()
        }

        pub(crate) fn gemm_f32_entry(
            &self,
        ) -> Result<&(wgpu::ComputePipeline, (u32, u32)), String> {
            self.gemm_f32
                .get_or_init(|| {
                    match pipeline_one(
                        self,
                        &self.gemm_layout,
                        &wgsl_tiled_gemm(GemmFmt::F32),
                        "gemm",
                        "tiled-f32",
                    ) {
                        Ok(pipe) => Ok((pipe, WIDE64)),
                        Err(_) => Ok((
                            pipeline_one(
                                self,
                                &self.gemm_layout,
                                &wgsl_basic_gemm(false),
                                "gemm",
                                "gemm-f32",
                            )?,
                            (TILE, TILE),
                        )),
                    }
                })
                .as_ref()
                .map_err(Clone::clone)
        }

        pub(crate) fn ternary_pipeline(&self) -> Result<&wgpu::ComputePipeline, String> {
            self.ternary
                .get_or_init(|| {
                    pipeline_one(
                        self,
                        &self.ternary_layout,
                        include_str!("ternary.wgsl"),
                        "gemm",
                        "ternary",
                    )
                })
                .as_ref()
                .map_err(Clone::clone)
        }

        pub(crate) fn ternary_tiled_pipeline(&self) -> Option<&wgpu::ComputePipeline> {
            self.ternary_tiled
                .get_or_init(|| {
                    self.quantize_pipeline()?;
                    pipeline_one(
                        self,
                        &self.ternary_layout,
                        include_str!("tiled_ternary.wgsl"),
                        "gemm",
                        "tiled-ternary",
                    )
                    .ok()
                })
                .as_ref()
        }

        pub(crate) fn quantize_pipeline(&self) -> Option<&wgpu::ComputePipeline> {
            self.quantize
                .get_or_init(|| {
                    pipeline_one(
                        self,
                        &self.quantize_layout,
                        include_str!("quantize_group128.wgsl"),
                        "quantize",
                        "quantize-g128",
                    )
                    .ok()
                })
                .as_ref()
        }

        pub(crate) fn quantize_layout(&self) -> &wgpu::BindGroupLayout {
            &self.quantize_layout
        }

        pub(crate) fn upload(&self, label: &str, bytes: &[u8]) -> Result<wgpu::Buffer, String> {
            self.upload_buffer(label, bytes, Upload::AtLoad)
        }

        fn check_storage_bytes(&self, bytes: u64, what: &str) -> Result<(), String> {
            let limits = self.device.limits();
            if bytes > limits.max_buffer_size || bytes > limits.max_storage_buffer_binding_size {
                Err(format!(
                    "{what} is {bytes} bytes, above the GPU buffer limit"
                ))
            } else {
                Ok(())
            }
        }

        fn check_staging_bytes(&self, bytes: u64, what: &str) -> Result<(), String> {
            let cap = bytes
                .checked_next_power_of_two()
                .ok_or_else(|| format!("{what} is {bytes} bytes, above the GPU buffer limit"))?
                .max(256);
            if cap > self.device.limits().max_buffer_size {
                Err(format!(
                    "{what} staging is {cap} bytes, above the GPU buffer limit"
                ))
            } else {
                Ok(())
            }
        }

        fn upload_buffer(
            &self,
            label: &str,
            bytes: &[u8],
            mode: Upload,
        ) -> Result<wgpu::Buffer, String> {
            #[cfg(test)]
            if FAIL_THREAD_UPLOAD.with(|flag| flag.replace(false)) {
                SIMULATED_UPLOAD_ATTEMPTS.fetch_add(1, Ordering::SeqCst);
                return Err(format!("{label}: simulated upload failure"));
            }
            if bytes.is_empty() {
                return Err(format!("{label} is empty"));
            }
            let padded;
            let data = if bytes.len().is_multiple_of(4) {
                bytes
            } else {
                let mut copy = bytes.to_vec();
                copy.resize(copy.len().next_multiple_of(4), 0);
                padded = copy;
                &padded
            };
            let size = u64::try_from(data.len()).map_err(|_| format!("{label} is too large"))?;
            self.check_storage_bytes(size, label)?;
            let scopes = push_scopes(&self.device);
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let batched = matches!(mode, Upload::AtLoad)
                && (64 << 10..=UPLOAD_SLOT_BYTES * 8).contains(&size)
                && self.upload_ring.lock().write(
                    &self.device,
                    &self.queue,
                    &buffer,
                    data,
                    &self.has_pending_upload,
                );
            if !batched {
                self.flush_uploads();
                self.queue.write_buffer(&buffer, 0, data);
            }
            pop_scopes(scopes)?;
            if !batched
                && matches!(mode, Upload::AtLoad)
                && self.staged.fetch_add(size, Ordering::Relaxed) + size >= STAGED_FLUSH
            {
                self.flush_staged();
            }
            Ok(buffer)
        }

        /// Submits any pending weight-upload copy commands so subsequent compute
        /// passes see uploaded weights. Zero-cost atomic check when idle.
        #[inline(always)]
        pub(crate) fn flush_uploads(&self) {
            if self.has_pending_upload.load(Ordering::Acquire) {
                self.upload_ring
                    .lock()
                    .submit_active(&self.queue, &self.has_pending_upload);
            }
        }

        /// Submits queued weight writes and waits only on the *previous* upload
        /// submission so at most two `STAGED_FLUSH` batches live on the host while
        /// GPU copies overlap with reading the next weights.
        fn flush_staged(&self) {
            self.staged.store(0, Ordering::Relaxed);
            let t0 = if self.timestamps {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let prev = {
                let mut slot = self.prev_upload.lock();
                let next = self.queue.submit([]);
                slot.replace(next)
            };
            if let Some(prev) = prev {
                let _ = self.device.poll(wgpu::PollType::Wait {
                    submission_index: Some(prev),
                    timeout: Some(READBACK_LIMIT),
                });
            }
            if let Some(t0) = t0 {
                crate::log(&format!(
                    "gpu flush {:.1} ms",
                    t0.elapsed().as_secs_f64() * 1000.0
                ));
            }
        }

        fn flush_writes(&self) {
            self.staged.store(0, Ordering::Relaxed);
            let t0 = if self.timestamps {
                Some(std::time::Instant::now())
            } else {
                None
            };
            self.flush_uploads();
            *self.prev_upload.lock() = None;
            self.queue.submit([]);
            self.instance.poll_all(true);
            if let Some(t0) = t0 {
                crate::log(&format!(
                    "gpu flush {:.1} ms",
                    t0.elapsed().as_secs_f64() * 1000.0
                ));
            }
        }

        /// Frees the pooled activation and staging buffers, then lets the device
        /// finish the destruction of every buffer that was dropped.
        fn trim(&self) {
            {
                let mut pool = self.gate.lock();
                pool.storage.clear();
                pool.upload = None;
                pool.held = 0;
                pool.staging = None;
                pool.staging_cap = 0;
            }
            self.upload_ring
                .lock()
                .release(&self.queue, &self.has_pending_upload);
            self.save_cache();
            self.flush_writes();
        }

        fn bias_buffer(
            &self,
            bias: Option<&[f32]>,
            mode: Upload,
        ) -> Result<Option<wgpu::Buffer>, String> {
            match bias {
                Some(bias) if !bias.is_empty() => self
                    .upload_buffer("trit-bias", bytemuck::cast_slice(bias), mode)
                    .map(Some),
                _ => Ok(None),
            }
        }

        /// Warm the lazy pipelines needed by `layer` BEFORE acquiring `gate` or `SCOPE_LOCK`.
        fn ensure_layer_pipes(&self, layer: &Layer) -> Result<(), String> {
            let kind = layer.kind.of_mat();
            if kind == MatKind::Ternary {
                let _ = self.quantize_pipeline();
                let _ = self.ternary_pipeline()?;
            }
            Tiles::of(self, kind, layer.k)?;
            Ok(())
        }

        /// `x` is `rows x k`. The result is `rows x n`.
        fn forward(
            &self,
            layer: &Layer,
            x: &[f32],
            rows: usize,
            relu: bool,
            ternary_tiled: Option<&wgpu::ComputePipeline>,
        ) -> Result<Buf, String> {
            self.ensure_layer_pipes(layer)?;
            let m = u32::try_from(rows).map_err(|_| format!("gemm has {rows} rows"))?;
            let (n, k) = (layer.n, layer.k);
            if m == 0 || n == 0 {
                return Ok(Buf::scratch(0));
            }
            let cells = rows
                .checked_mul(k as usize)
                .ok_or_else(|| format!("gemm input {rows}x{k} overflows"))?;
            if x.len() < cells {
                return Err(format!("gemm input has {} values, needs {cells}", x.len()));
            }
            let x_bytes = (cells * 4) as u64;
            let y_cells = rows
                .checked_mul(n as usize)
                .ok_or_else(|| format!("gemm output {rows}x{n} overflows"))?;
            let y_bytes = (y_cells * 4) as u64;
            self.check_storage_bytes(x_bytes, "gemm input")?;
            self.check_storage_bytes(y_bytes, "gemm output")?;
            self.check_staging_bytes(y_bytes, "gemm output")?;
            let is_ternary = matches!(layer.kind, Kind::Ternary { .. });

            let mut pool = self.gate.lock();
            let scopes = push_scopes(&self.device);
            let x_buf = pool.take(&self.device, x_bytes);
            let xq_buf = is_ternary.then(|| pool.take(&self.device, x_bytes));
            let y_buf = pool.take(&self.device, y_bytes);
            let staging = pool.staging(&self.device, y_bytes);
            let step = match self.gemm_step(
                layer,
                m,
                relu,
                ternary_tiled,
                &x_buf,
                xq_buf.as_ref(),
                &y_buf,
                &self.params,
            ) {
                Ok(step) => step,
                Err(err) => {
                    pool.finish_call(
                        pop_scopes(scopes).is_ok(),
                        [
                            Some((x_bytes, x_buf)),
                            xq_buf.map(|b| (x_bytes, b)),
                            Some((y_bytes, y_buf)),
                        ],
                    );
                    return Err(err);
                }
            };
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("trit-gemm"),
                });
            let bytes = bytemuck::cast_slice(&x[..cells]);
            if !pool.write_activation(&self.device, &mut encoder, &x_buf, bytes) {
                self.queue.write_buffer(&x_buf, 0, bytes);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("trit-gemm"),
                    timestamp_writes: None,
                });
                self.dispatch_gemm_step(&mut pass, &step, m, k);
            }
            encoder.copy_buffer_to_buffer(&y_buf, 0, &staging, 0, y_bytes);
            self.flush_uploads();
            self.queue.submit([encoder.finish()]);
            let values = read_buf_on(&self.device, &staging, y_bytes, y_cells);
            let scope_error = pop_scopes(scopes);
            pool.finish_call(
                values.is_ok() && scope_error.is_ok(),
                [
                    Some((x_bytes, x_buf)),
                    xq_buf.map(|b| (x_bytes, b)),
                    Some((y_bytes, y_buf)),
                ],
            );
            drop(pool);
            scope_error?;
            values
        }

        fn dispatch_gemm_step(
            &self,
            pass: &mut wgpu::ComputePass<'_>,
            step: &GemmStep,
            m: u32,
            k: u32,
        ) {
            if let Some(q_bind) = &step.quantize {
                if let Some(q_pipe) = self.quantize_pipeline() {
                    pass.set_pipeline(q_pipe);
                    pass.set_bind_group(0, q_bind, &[]);
                    pass.dispatch_workgroups(k / 128, m, 1);
                }
            }
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(0, &step.bind, &[]);
            pass.dispatch_workgroups(step.groups.0, step.groups.1, 1);
        }

        #[allow(clippy::too_many_arguments)]
        fn gemm_step(
            &self,
            layer: &Layer,
            m: u32,
            relu: bool,
            ternary_tiled: Option<&wgpu::ComputePipeline>,
            x_buf: &wgpu::Buffer,
            xq_buf: Option<&wgpu::Buffer>,
            y_buf: &wgpu::Buffer,
            params_buf: &wgpu::Buffer,
        ) -> Result<GemmStep, String> {
            let (n, k) = (layer.n, layer.k);
            let is_ternary = matches!(layer.kind, Kind::Ternary { .. });
            let (pipeline, (tile_m, tile_n)) = match ternary_tiled {
                Some(tiled) if is_ternary => (tiled.clone(), VEC4_TILE),
                None if is_ternary => (self.ternary_pipeline()?.clone(), (TILE, TILE)),
                _ => {
                    let tiles = Tiles::of(self, layer.kind.of_mat(), k)?;
                    let (pipe, tile) = tiles.pick(m, n);
                    (pipe.clone(), tile)
                }
            };
            let limit = self.device.limits().max_compute_workgroups_per_dimension;
            let groups_n = n.div_ceil(tile_n);
            let groups_m = m.div_ceil(tile_m);
            if groups_n > limit
                || groups_m > limit
                || (is_ternary && (m > limit || k / 128 > limit))
            {
                return Err(format!("gemm {m}x{n} exceeds the GPU workgroup limit"));
            }
            let extra_flags = match &layer.kind {
                Kind::Int8 { group_shift, .. } => (*group_shift & 0xf) << 2,
                _ => 0,
            };
            let flags = u32::from(layer.bias.is_some()) * FLAG_BIAS
                + u32::from(relu) * FLAG_RELU
                + extra_flags;
            self.queue.write_buffer(
                params_buf,
                0,
                bytemuck::bytes_of(&Params { m, n, k, flags }),
            );
            let bias = layer.bias.as_ref().unwrap_or(&self.dummy);
            let quantize = if is_ternary {
                let xq = xq_buf.ok_or_else(|| "missing ternary activation buffer".to_string())?;
                Some(bind_group(
                    &self.device,
                    &self.quantize_layout,
                    "trit-quantize",
                    &[x_buf, xq, params_buf],
                ))
            } else {
                None
            };
            let bind = match &layer.kind {
                Kind::F32(weight) | Kind::F16(weight) => bind_group(
                    &self.device,
                    &self.gemm_layout,
                    "trit-gemm",
                    &[x_buf, weight, y_buf, bias, params_buf],
                ),
                Kind::Int8 { codes, scales, .. } => bind_group(
                    &self.device,
                    &self.ternary_layout,
                    "trit-int8",
                    &[x_buf, codes, scales, y_buf, bias, params_buf],
                ),
                Kind::Ternary { codes, scales } => bind_group(
                    &self.device,
                    &self.ternary_layout,
                    "trit-ternary",
                    &[
                        xq_buf.expect("ternary activation buffer"),
                        codes,
                        scales,
                        y_buf,
                        bias,
                        params_buf,
                    ],
                ),
                Kind::Cuda(_) => unreachable!("cuda layer passed to wgpu"),
            };
            Ok(GemmStep {
                pipeline,
                bind,
                quantize,
                groups: (groups_n, groups_m),
            })
        }

        /// Runs `first(x) -> Gelu::Exact -> second` on the device in one submission,
        /// keeping the `rows x first.n` intermediate on the GPU.
        fn forward_gelu_pair(
            &self,
            first: &Layer,
            second: &Layer,
            x: &[f32],
            rows: usize,
        ) -> Result<Buf, String> {
            let gelu_pipe = self
                .gelu_pipeline()
                .ok_or_else(|| "GPU exact GELU pipeline is unavailable".to_string())?;
            self.ensure_layer_pipes(first)?;
            self.ensure_layer_pipes(second)?;
            let first_tern = matches!(first.kind, Kind::Ternary { .. });
            let second_tern = matches!(second.kind, Kind::Ternary { .. });
            let first_tiled = first_tern.then(|| self.ternary_tiled_pipeline()).flatten();
            let second_tiled = second_tern.then(|| self.ternary_tiled_pipeline()).flatten();
            let m = u32::try_from(rows).map_err(|_| format!("ffn has {rows} rows"))?;
            if first.n != second.k {
                return Err(format!(
                    "ffn width mismatch: first outputs {}, second expects {}",
                    first.n, second.k
                ));
            }
            let (k1, mid, n2) = (first.k, first.n, second.n);
            if m == 0 || n2 == 0 {
                return Ok(Buf::scratch(0));
            }
            if mid == 0 {
                return Err("ffn intermediate width is zero".into());
            }
            let x_cells = rows
                .checked_mul(k1 as usize)
                .ok_or_else(|| format!("ffn input {rows}x{k1} overflows"))?;
            if x.len() < x_cells {
                return Err(format!("ffn input has {} values, needs {x_cells}", x.len()));
            }
            let mid_cells = rows
                .checked_mul(mid as usize)
                .ok_or_else(|| format!("ffn hidden {rows}x{mid} overflows"))?;
            let mid_u32 = u32::try_from(mid_cells)
                .map_err(|_| format!("ffn hidden has {mid_cells} values"))?;
            let y_cells = rows
                .checked_mul(n2 as usize)
                .ok_or_else(|| format!("ffn output {rows}x{n2} overflows"))?;
            let limit = self.device.limits().max_compute_workgroups_per_dimension;
            let gelu_groups = mid_u32.div_ceil(256);
            let gelu_x = gelu_groups.min(limit);
            let gelu_y = gelu_groups.div_ceil(gelu_x.max(1));
            if gelu_y > limit {
                return Err(format!(
                    "ffn gelu {mid_u32} exceeds the GPU workgroup limit"
                ));
            }

            let x_bytes = (x_cells * 4) as u64;
            let mid_bytes = (mid_cells * 4) as u64;
            let y_bytes = (y_cells * 4) as u64;
            self.check_storage_bytes(x_bytes, "ffn input")?;
            self.check_storage_bytes(mid_bytes, "ffn hidden")?;
            self.check_storage_bytes(y_bytes, "ffn output")?;
            self.check_staging_bytes(y_bytes, "ffn output")?;

            let mut pool = self.gate.lock();
            let scopes = push_scopes(&self.device);
            let x_buf = pool.take(&self.device, x_bytes);
            let mid_buf = pool.take(&self.device, mid_bytes);
            let y_buf = pool.take(&self.device, y_bytes);
            let xq1_buf = first_tern.then(|| pool.take(&self.device, x_bytes));
            let xq2_buf = second_tern.then(|| pool.take(&self.device, mid_bytes));
            let staging = pool.staging(&self.device, y_bytes);

            let step1 = self.gemm_step(
                first,
                m,
                false,
                first_tiled,
                &x_buf,
                xq1_buf.as_ref(),
                &mid_buf,
                &self.params,
            );
            let step2 = self.gemm_step(
                second,
                m,
                false,
                second_tiled,
                &mid_buf,
                xq2_buf.as_ref(),
                &y_buf,
                &self.params_second,
            );
            let (s1, s2) = match (step1, step2) {
                (Ok(s1), Ok(s2)) => (s1, s2),
                (Err(err), _) | (_, Err(err)) => {
                    pool.finish_call(
                        pop_scopes(scopes).is_ok(),
                        [
                            Some((x_bytes, x_buf)),
                            Some((mid_bytes, mid_buf)),
                            Some((y_bytes, y_buf)),
                            xq1_buf.map(|b| (x_bytes, b)),
                            xq2_buf.map(|b| (mid_bytes, b)),
                        ],
                    );
                    return Err(err);
                }
            };

            self.queue.write_buffer(
                &self.params_gelu,
                0,
                bytemuck::bytes_of(&GeluParams {
                    n: mid_u32,
                    stride: gelu_x,
                    zero: 0,
                    _pad: 0,
                }),
            );
            let gelu_bind = bind_group(
                &self.device,
                &self.gelu_layout,
                "trit-gelu",
                &[&mid_buf, &self.params_gelu],
            );

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("trit-ffn"),
                });
            let bytes = bytemuck::cast_slice(&x[..x_cells]);
            if !pool.write_activation(&self.device, &mut encoder, &x_buf, bytes) {
                self.queue.write_buffer(&x_buf, 0, bytes);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("trit-ffn"),
                    timestamp_writes: None,
                });
                self.dispatch_gemm_step(&mut pass, &s1, m, k1);
                pass.set_pipeline(gelu_pipe);
                pass.set_bind_group(0, &gelu_bind, &[]);
                pass.dispatch_workgroups(gelu_x, gelu_y, 1);
                self.dispatch_gemm_step(&mut pass, &s2, m, mid);
            }
            encoder.copy_buffer_to_buffer(&y_buf, 0, &staging, 0, y_bytes);
            self.flush_uploads();
            self.queue.submit([encoder.finish()]);
            let values = read_buf_on(&self.device, &staging, y_bytes, y_cells);
            let scope_error = pop_scopes(scopes);
            pool.finish_call(
                values.is_ok() && scope_error.is_ok(),
                [
                    Some((x_bytes, x_buf)),
                    Some((mid_bytes, mid_buf)),
                    Some((y_bytes, y_buf)),
                    xq1_buf.map(|b| (x_bytes, b)),
                    xq2_buf.map(|b| (mid_bytes, b)),
                ],
            );
            drop(pool);
            scope_error?;
            values
        }
    }

    impl Pool {
        /// Returns buffers to the pool on success, or drops `upload`/`staging` on
        /// error so a pending map cannot poison later calls.
        fn finish_call(
            &mut self,
            ok: bool,
            bufs: impl IntoIterator<Item = Option<(u64, wgpu::Buffer)>>,
        ) {
            if ok {
                for (bytes, buf) in bufs.into_iter().flatten() {
                    self.give(bytes, buf);
                }
            } else {
                self.upload = None;
                self.staging = None;
                self.staging_cap = 0;
            }
        }

        fn write_activation(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            target: &wgpu::Buffer,
            data: &[u8],
        ) -> bool {
            let size = data.len() as u64;
            if !(1 << 20..=32 << 20).contains(&size) {
                return false;
            }
            let cap = size.next_power_of_two();
            if cap > device.limits().max_buffer_size {
                return false;
            }
            if self
                .upload
                .as_ref()
                .is_none_or(|(buffer, _)| buffer.size() < size)
            {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("trit-upload"),
                    size: cap,
                    usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: true,
                });
                self.upload = Some((buffer, Arc::new(AtomicBool::new(true))));
            }
            let (buffer, ready) = self.upload.as_ref().unwrap();
            if !ready.swap(false, Ordering::Acquire) {
                return false;
            }
            let Ok(mut view) = buffer.slice(..size).get_mapped_range_mut() else {
                self.upload = None;
                return false;
            };
            view.copy_from_slice(data);
            drop(view);
            buffer.unmap();
            encoder.copy_buffer_to_buffer(buffer, 0, target, 0, size);
            let ready = ready.clone();
            encoder.map_buffer_on_submit(buffer, wgpu::MapMode::Write, .., move |result| {
                ready.store(result.is_ok(), Ordering::Release);
            });
            true
        }

        fn take(&mut self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
            let size = size.max(4);
            if let Some(buffer) = self.storage.get_mut(&size).and_then(Vec::pop) {
                self.held -= size;
                return buffer;
            }
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-activation"),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        }

        fn give(&mut self, size: u64, buffer: wgpu::Buffer) {
            let size = size.max(4);
            // Each take length gives buffers of its own sizes. Without a limit a
            // program that never calls `release_memory` kept them all.
            if self.held + size > POOL_BYTES {
                self.storage.clear();
                self.held = 0;
            }
            let slot = self.storage.entry(size).or_default();
            if slot.len() < POOL_PER_SIZE && size <= POOL_BYTES {
                slot.push(buffer);
                self.held += size;
            }
        }

        fn staging(&mut self, device: &wgpu::Device, need: u64) -> wgpu::Buffer {
            if self.staging_cap < need {
                let cap = need.next_power_of_two().max(256);
                self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("trit-staging"),
                    size: cap,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.staging_cap = cap;
            }
            self.staging.as_ref().unwrap().clone()
        }
    }

    impl Drop for Layer {
        fn drop(&mut self) {
            if self.weight_bytes != 0 {
                if let Some(Ok(gpu)) = GPU.get() {
                    gpu.wgpu()
                        .weight_bytes
                        .fetch_sub(self.weight_bytes, Ordering::Relaxed);
                }
            }
        }
    }
    impl Layer {
        // Account only complete layers. Failed uploads leave no live weights.
        fn account(mut self, gpu: &WgpuGpu) -> Self {
            let bytes = match &self.kind {
                Kind::F32(w) | Kind::F16(w) => w.size(),
                Kind::Int8 { codes, scales, .. } | Kind::Ternary { codes, scales } => {
                    codes.size() + scales.size()
                }
                Kind::Cuda(_) => unreachable!(),
            };
            self.weight_bytes = bytes + self.bias.as_ref().map_or(0, wgpu::Buffer::size);
            gpu.weight_bytes
                .fetch_add(self.weight_bytes, Ordering::Relaxed);
            self
        }

        /// f32 weights, row-major `[n][k]`.
        pub fn f32(
            n: usize,
            k: usize,
            weight: &[f32],
            bias: Option<&[f32]>,
            mode: Upload,
        ) -> Result<Self, String> {
            let gpu = Gpu::get()?;
            if gpu.is_cuda() {
                let layer = super::cuda::CudaLayer::f32(n, k, weight, bias)?;
                return Ok(Self {
                    n: layer.rows(),
                    k: layer.cols(),
                    kind: Kind::Cuda(layer),
                    weight_bytes: 0,
                    bias: None,
                });
            }
            let gpu = gpu.wgpu();
            check_len("f32", n, k, weight.len())?;
            Ok(Self {
                weight_bytes: 0,
                kind: Kind::F32(gpu.upload_buffer(
                    "trit-f32",
                    bytemuck::cast_slice(weight),
                    mode,
                )?),
                n: dim(n)?,
                k: dim(k)?,
                bias: gpu.bias_buffer(bias, mode)?,
            }
            .account(gpu))
        }

        /// f16 weights as bits, row-major `[n][k]`.
        pub fn f16_bits(
            n: usize,
            k: usize,
            bits: &[u16],
            bias: Option<&[f32]>,
            mode: Upload,
        ) -> Result<Self, String> {
            let gpu = Gpu::get()?;
            if gpu.is_cuda() {
                let layer = super::cuda::CudaLayer::f16_bits(n, k, bits, bias)?;
                return Ok(Self {
                    n: layer.rows(),
                    k: layer.cols(),
                    kind: Kind::Cuda(layer),
                    weight_bytes: 0,
                    bias: None,
                });
            }
            let gpu = gpu.wgpu();
            check_len("f16", n, k, bits.len())?;
            // `upload` pads an odd count of halves to a whole word.
            Ok(Self {
                weight_bytes: 0,
                kind: Kind::F16(gpu.upload_buffer("trit-f16", bytemuck::cast_slice(bits), mode)?),
                n: dim(n)?,
                k: dim(k)?,
                bias: gpu.bias_buffer(bias, mode)?,
            }
            .account(gpu))
        }

        /// Signed int8 codes row-major `[n][k]` and f32 scales `[n][k / group]`
        /// (`group` is 32 or 128, `k` is a multiple of `group` and 32).
        pub fn int8_bytes(
            n: usize,
            k: usize,
            group: usize,
            codes: &[i8],
            scales: &[f32],
            bias: Option<&[f32]>,
            mode: Upload,
        ) -> Result<Self, String> {
            if Gpu::get()?.is_cuda() {
                let layer = super::cuda::CudaLayer::int8_bytes(n, k, group, codes, scales, bias)?;
                return Ok(Self {
                    n: layer.rows(),
                    k: layer.cols(),
                    kind: Kind::Cuda(layer),
                    weight_bytes: 0,
                    bias: None,
                });
            }
            check_len("int8", n, k, codes.len())?;
            Self::int8_inner(n, k, group, bytemuck::cast_slice(codes), scales, bias, mode)
        }

        /// Signed int8 codes packed 4 per little-endian `u32` word `[n][k / 4]` and
        /// f32 scales `[n][k / group]` (`group` is 32 or 128, `k` multiple of 32).
        pub fn int8_words(
            n: usize,
            k: usize,
            group: usize,
            words: &[u32],
            scales: &[f32],
            bias: Option<&[f32]>,
            mode: Upload,
        ) -> Result<Self, String> {
            if Gpu::get()?.is_cuda() {
                let layer = super::cuda::CudaLayer::int8_words(n, k, group, words, scales, bias)?;
                return Ok(Self {
                    n: layer.rows(),
                    k: layer.cols(),
                    kind: Kind::Cuda(layer),
                    weight_bytes: 0,
                    bias: None,
                });
            }
            let expected_words = k
                .checked_div(4)
                .and_then(|k4| n.checked_mul(k4))
                .ok_or_else(|| format!("int8 gpu layer {n}x{k} overflows"))?;
            if !k.is_multiple_of(4) || words.len() != expected_words {
                return Err(format!(
                    "int8 gpu layer {n}x{k} has {} packed words, expected {expected_words}",
                    words.len()
                ));
            }
            Self::int8_inner(n, k, group, bytemuck::cast_slice(words), scales, bias, mode)
        }

        fn int8_inner(
            n: usize,
            k: usize,
            group: usize,
            code_bytes: &[u8],
            scales: &[f32],
            bias: Option<&[f32]>,
            mode: Upload,
        ) -> Result<Self, String> {
            let group_shift = match group {
                32 => 5u32,
                128 => 7u32,
                _ => return Err(format!("int8 gpu layer unsupported group size {group}")),
            };
            let gpu = Gpu::get()?.wgpu();
            if !gpu.fast_int8_dot && gpu.tiled(MatKind::Int8, 64).is_none() {
                return Err("GPU int8 tiled pipeline is unavailable".into());
            }
            let groups = k / group;
            let expected_scales = n
                .checked_mul(groups)
                .ok_or_else(|| format!("int8 gpu layer {n}x{k} scales overflow"))?;
            if !k.is_multiple_of(32) || !k.is_multiple_of(group) || scales.len() != expected_scales
            {
                return Err(format!(
                    "int8 gpu layer {n}x{k} (group {group}) does not match its pack"
                ));
            }
            Ok(Self {
                weight_bytes: 0,
                kind: Kind::Int8 {
                    codes: gpu.upload_buffer("trit-int8-codes", code_bytes, mode)?,
                    scales: gpu.upload_buffer(
                        "trit-int8-scales",
                        bytemuck::cast_slice(scales),
                        mode,
                    )?,
                    group_shift,
                },
                n: dim(n)?,
                k: dim(k)?,
                bias: gpu.bias_buffer(bias, mode)?,
            }
            .account(gpu))
        }

        /// Ternary codes packed 16 per `u32`, and f32 scales `[n][k / 128]`.
        pub fn ternary(
            n: usize,
            k: usize,
            codes: &[u32],
            scales: &[f32],
            bias: Option<&[f32]>,
        ) -> Result<Self, String> {
            let gpu = Gpu::get()?;
            if gpu.is_cuda() {
                let layer = super::cuda::CudaLayer::ternary(n, k, codes, scales, bias)?;
                return Ok(Self {
                    n: layer.rows(),
                    k: layer.cols(),
                    kind: Kind::Cuda(layer),
                    weight_bytes: 0,
                    bias: None,
                });
            }
            let gpu = gpu.wgpu();
            if gpu.quantize_pipeline().is_none() {
                return Err("GPU ternary activation quantizer is unavailable".into());
            }
            let words = k / 16;
            let groups = k / 128;
            if !k.is_multiple_of(128)
                || n.checked_mul(words) != Some(codes.len())
                || n.checked_mul(groups) != Some(scales.len())
            {
                return Err(format!("ternary gpu layer {n}x{k} does not match its pack"));
            }
            Ok(Self {
                weight_bytes: 0,
                kind: Kind::Ternary {
                    codes: gpu.upload("trit-codes", bytemuck::cast_slice(codes))?,
                    scales: gpu.upload("trit-scales", bytemuck::cast_slice(scales))?,
                },
                n: dim(n)?,
                k: dim(k)?,
                bias: gpu.bias_buffer(bias, Upload::AtLoad)?,
            }
            .account(gpu))
        }

        pub fn forward(&self, x: &[f32], rows: usize, relu: bool) -> Result<Buf, String> {
            if let Kind::Cuda(layer) = &self.kind {
                return layer.forward(x, rows, relu);
            }
            let gpu = Gpu::get()?.wgpu();
            let tiled = matches!(self.kind, Kind::Ternary { .. })
                .then(|| gpu.ternary_tiled_pipeline())
                .flatten();
            gpu.forward(self, x, rows, relu, tiled)
        }

        pub fn forward_gelu_pair(
            &self,
            second: &Self,
            x: &[f32],
            rows: usize,
        ) -> Result<Buf, String> {
            if let (Kind::Cuda(first), Kind::Cuda(second)) = (&self.kind, &second.kind) {
                return first.forward_gelu_pair(second, x, rows);
            }
            let gpu = Gpu::get()?.wgpu();
            gpu.forward_gelu_pair(self, second, x, rows)
        }

        pub(crate) fn as_cuda(&self) -> Option<&super::cuda::CudaLayer> {
            match &self.kind {
                Kind::Cuda(layer) => Some(layer),
                _ => None,
            }
        }

        pub(crate) fn rows(&self) -> u32 {
            self.n
        }

        pub(crate) fn cols(&self) -> u32 {
            self.k
        }

        pub(crate) fn bias(&self) -> Option<&wgpu::Buffer> {
            self.bias.as_ref()
        }

        pub(crate) fn weights(&self) -> Weights<'_> {
            match &self.kind {
                Kind::F32(weight) => Weights::F32(weight),
                Kind::F16(weight) => Weights::F16(weight),
                Kind::Int8 {
                    codes,
                    scales,
                    group_shift,
                } => Weights::Int8 {
                    codes,
                    scales,
                    group_shift: *group_shift,
                },
                Kind::Ternary { codes, scales } => Weights::Ternary { codes, scales },
                Kind::Cuda(_) => unreachable!("cuda layer passed to wgpu"),
            }
        }
    }

    /// Borrowed weight buffers of one [`Layer`].
    pub(crate) enum Weights<'a> {
        F32(&'a wgpu::Buffer),
        F16(&'a wgpu::Buffer),
        Int8 {
            codes: &'a wgpu::Buffer,
            scales: &'a wgpu::Buffer,
            group_shift: u32,
        },
        Ternary {
            codes: &'a wgpu::Buffer,
            scales: &'a wgpu::Buffer,
        },
    }

    /// Does nothing before the first GPU load.
    pub fn trim() {
        super::cuda::trim_if_init();
        if let Some(Ok(gpu)) = GPU.get() {
            if let GpuBackend::Wgpu(wgpu) = &gpu.backend {
                wgpu.trim();
            }
        }
    }

    pub fn weight_bytes() -> u64 {
        let wgpu_bytes = GPU
            .get()
            .and_then(|gpu| gpu.as_ref().ok())
            .map(|gpu| match &gpu.backend {
                GpuBackend::Cuda(_) => 0,
                GpuBackend::Wgpu(wgpu) => wgpu.weight_bytes.load(Ordering::Relaxed),
            })
            .unwrap_or(0);
        super::cuda::weight_bytes().saturating_add(wgpu_bytes)
    }

    /// Held while error scopes are open. A thread can take it again: a call that
    /// compiled a shader inside its scopes waited for itself, and never ended.
    static SCOPE_LOCK: ReentrantMutex<()> = ReentrantMutex::new(());

    #[cfg(test)]
    pub(crate) fn gpu_required() -> bool {
        std::env::var("TRIT_TEST_REQUIRE_GPU").as_deref() == Ok("1")
    }

    #[cfg(test)]
    pub(super) fn test_gpu(require_for_case: bool) -> Option<&'static WgpuGpu> {
        match Gpu::get() {
            Ok(gpu) if !gpu.is_cuda() => Some(gpu.wgpu()),
            Ok(_) => None,
            Err(error) if require_for_case || gpu_required() => {
                panic!("required GPU unavailable: {error}")
            }
            Err(_) => None,
        }
    }

    pub(crate) struct Scopes {
        // Fields drop top-to-bottom: reverse of push order, then `_lock` last.
        validation: wgpu::ErrorScopeGuard,
        memory: wgpu::ErrorScopeGuard,
        internal: wgpu::ErrorScopeGuard,
        _lock: parking_lot::ReentrantMutexGuard<'static, ()>,
    }

    struct GemmStep {
        pipeline: wgpu::ComputePipeline,
        bind: wgpu::BindGroup,
        quantize: Option<wgpu::BindGroup>,
        groups: (u32, u32),
    }

    pub(crate) fn push_scopes(device: &wgpu::Device) -> Scopes {
        let lock = SCOPE_LOCK.lock();
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        Scopes {
            validation,
            memory,
            internal,
            _lock: lock,
        }
    }

    pub(crate) fn pop_scopes(scopes: Scopes) -> Result<(), String> {
        let Scopes {
            validation,
            memory,
            internal,
            _lock,
        } = scopes;
        let mut message = None;
        for error in [
            pollster::block_on(validation.pop()),
            pollster::block_on(memory.pop()),
            pollster::block_on(internal.pop()),
        ]
        .into_iter()
        .flatten()
        {
            message.get_or_insert(error.to_string());
        }
        match message {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn dim(value: usize) -> Result<u32, String> {
        u32::try_from(value).map_err(|_| format!("layer dimension {value} does not fit in u32"))
    }

    fn check_len(kind: &str, n: usize, k: usize, len: usize) -> Result<(), String> {
        if n.checked_mul(k) == Some(len) {
            Ok(())
        } else {
            Err(format!("{kind} gpu layer {n}x{k} has {len} weights"))
        }
    }

    fn profile_requested() -> bool {
        matches!(std::env::var("TRIT_GPU_PROFILE").as_deref(), Ok("1"))
    }

    fn check_adapter_info(info: &wgpu::AdapterInfo) -> Result<(), String> {
        if info.device_type == wgpu::DeviceType::Cpu {
            Err(format!(
                "software adapter only ({}, {})",
                info.name,
                backend_name(info.backend)
            ))
        } else {
            Ok(())
        }
    }

    fn backend_name(backend: wgpu::Backend) -> &'static str {
        match backend {
            wgpu::Backend::Dx12 => "Dx12",
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Metal => "Metal",
            wgpu::Backend::Gl => "Gl",
            wgpu::Backend::BrowserWebGpu => "WebGpu",
            _ => "Gpu",
        }
    }

    #[derive(Clone, Copy)]
    pub(super) enum GemmFmt {
        F32,
        F16,
        F16Unpack,
    }

    #[derive(Clone, Copy)]
    pub(super) enum Vec4Fmt {
        F32,
        F16,
        F16Unpack,
        Int8F32,
        Int8F16,
    }

    pub(super) fn wgsl_basic_gemm(f16_unpack: bool) -> String {
        let (w_type, load_w) = if f16_unpack {
            (
            "u32",
            "fn load_w(r: u32, c: u32) -> f32 { let i = r * p.k + c; let a = unpack2x16float(w[i >> 1u]); return select(a.x, a.y, (i & 1u) == 1u); }",
        )
        } else {
            (
                "f32",
                "fn load_w(r: u32, c: u32) -> f32 { return w[r * p.k + c]; }",
            )
        };
        include_str!("gemm_basic.wgsl")
            .replace("//W_TYPE//", w_type)
            .replace("//LOAD_W//", load_w)
    }

    pub(super) fn wgsl_tiled_gemm(fmt: GemmFmt) -> String {
        let (enable, w_type, load_w4) = match fmt {
        GemmFmt::F32 => (
            "",
            "f32",
            "fn load_w4(col: u32, k: u32) -> vec4<f32> {\n\
             if (col >= p.n || k >= p.k) { return vec4<f32>(0.0); }\n\
             let base = col * p.k + k;\n\
             if (k + 3u < p.k) { return vec4<f32>(w[base], w[base + 1u], w[base + 2u], w[base + 3u]); }\n\
             var v = vec4<f32>(0.0); v.x = w[base];\n\
             if (k + 1u < p.k) { v.y = w[base + 1u]; }\n\
             if (k + 2u < p.k) { v.z = w[base + 2u]; }\n\
             return v; }",
        ),
        GemmFmt::F16 => (
            "enable f16;",
            "vec2<f16>",
            "fn load_w1(i: u32) -> f32 { let a = w[i >> 1u]; return f32(select(a.x, a.y, (i & 1u) == 1u)); }\n\
             fn load_w4(col: u32, k: u32) -> vec4<f32> {\n\
             if (col >= p.n || k >= p.k) { return vec4<f32>(0.0); }\n\
             let base = col * p.k + k;\n\
             if ((base & 1u) == 0u && k + 3u < p.k) { let p0 = w[base >> 1u]; let p1 = w[(base >> 1u) + 1u]; return vec4<f32>(f32(p0.x), f32(p0.y), f32(p1.x), f32(p1.y)); }\n\
             var v = vec4<f32>(0.0); v.x = load_w1(base);\n\
             if (k + 1u < p.k) { v.y = load_w1(base + 1u); }\n\
             if (k + 2u < p.k) { v.z = load_w1(base + 2u); }\n\
             if (k + 3u < p.k) { v.w = load_w1(base + 3u); }\n\
             return v; }",
        ),
        GemmFmt::F16Unpack => (
            "",
            "u32",
            "fn load_w1(i: u32) -> f32 { let a = unpack2x16float(w[i >> 1u]); return select(a.x, a.y, (i & 1u) == 1u); }\n\
             fn load_w4(col: u32, k: u32) -> vec4<f32> {\n\
             if (col >= p.n || k >= p.k) { return vec4<f32>(0.0); }\n\
             let base = col * p.k + k;\n\
             if ((base & 1u) == 0u && k + 3u < p.k) { let p0 = unpack2x16float(w[base >> 1u]); let p1 = unpack2x16float(w[(base >> 1u) + 1u]); return vec4<f32>(p0.x, p0.y, p1.x, p1.y); }\n\
             var v = vec4<f32>(0.0); v.x = load_w1(base);\n\
             if (k + 1u < p.k) { v.y = load_w1(base + 1u); }\n\
             if (k + 2u < p.k) { v.z = load_w1(base + 2u); }\n\
             if (k + 3u < p.k) { v.w = load_w1(base + 3u); }\n\
             return v; }",
        ),
    };
        include_str!("tiled_gemm.wgsl")
            .replace("//ENABLE//", enable)
            .replace("//W_TYPE//", w_type)
            .replace("//LOAD_W4//", load_w4)
    }

    /// The product shader with tiles of 32 rows and `columns` columns (64 or 32).
    /// Four threads after each other load one tile of the weights, and with 32
    /// columns, where there are half as many, one of the rows too.
    pub(super) fn wgsl_tiled_vec4(fmt: Vec4Fmt, columns: usize) -> String {
        // Threads in a row, which is also the lines that they load at once.
        let across = columns / 4;
        let rows = 32 / across;
        let each = |range: std::ops::Range<usize>, line: &dyn Fn(usize) -> String| -> String {
            range.map(|i| line(i) + "\n").collect()
        };
        let slot = |i: usize| format!("let at{i} = (local + {}u) * PAD + k4;", i * across);
        let load_x =
            |i: usize| format!("if (g_x{i} < p.m) {{ xv{i} = x[g_x{i} * k4_stride + gk4]; }}");
        let row_slots = each(0..rows, &slot)
            + &each(0..rows, &|i| {
                format!("let g_x{i} = row_base + local + {}u;", i * across)
            });
        const DENSE_BIND: &str = "\
        @group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;\n\
        @group(0) @binding(1) var<storage, read> w: array<//WT//>;\n\
        @group(0) @binding(2) var<storage, read_write> y: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> bias: array<f32>;\n\
        @group(0) @binding(4) var<uniform> p: Params;";
        const INT8_BIND: &str = "\
        @group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;\n\
        @group(0) @binding(1) var<storage, read> codes: array<vec4<u32>>;\n\
        @group(0) @binding(2) var<storage, read> scales: array<f32>;\n\
        @group(0) @binding(3) var<storage, read_write> y: array<f32>;\n\
        @group(0) @binding(4) var<storage, read> bias: array<f32>;\n\
        @group(0) @binding(5) var<uniform> p: Params;";
        let dense_setup = each(rows..4, &slot)
            + &each(0..4, &|i| {
                format!("let g_w{i} = col_base + local + {}u;", i * across)
            });
        let int8_setup = "\
        let k16_stride = p.k >> 4u; let group_shift = (p.flags >> 2u) & 15u;\n\
        let groups_stride = p.k >> group_shift;\n\
        let w_col = linear >> 1u; let w_half = linear & 1u;\n\
        let g_w = col_base + w_col; let w_at = w_col * PAD + w_half * 4u;";
        let dense_load = |zero: &str, conv: &str| -> String {
            let load_w = |i: usize| {
                format!("if (g_w{i} < p.n) {{ wv{i} = {conv}(w[g_w{i} * k4_stride + gk4]); }}")
            };
            each(0..rows, &|i| format!("var xv{i} = vec4<f32>(0.0);"))
                + &each(0..4, &|i| format!("var wv{i} = {zero};"))
                + "if (gk4 < k4_stride) {\n"
                + &each(0..rows, &load_x)
                + &each(0..4, &load_w)
                + "}\n"
                + &each(0..rows, &|i| format!("xs[at{i}] = xv{i};"))
                + &each(0..4, &|i| format!("ws[at{i}] = wv{i};"))
        };
        let int8_load = |zero: &str| -> String {
            each(0..rows, &|i| {
                format!(
                    "var xv{i} = vec4<f32>(0.0); {} xs[at{i}] = xv{i};",
                    load_x(i)
                )
            }) + &format!(
                "var wv0 = {zero}; var wv1 = {zero}; var wv2 = {zero}; var wv3 = {zero};\n\
                 if (g_w < p.n) {{\n\
                     let g = (tile * BK) >> group_shift;\n\
                     let word = codes[g_w * k16_stride + tile * 2u + w_half];\n\
                     let scale = scales[g_w * groups_stride + g];\n\
                     wv0 = unpack_i8(word.x, scale); wv1 = unpack_i8(word.y, scale);\n\
                     wv2 = unpack_i8(word.z, scale); wv3 = unpack_i8(word.w, scale);\n\
                 }}\n\
                 ws[w_at] = wv0; ws[w_at + 1u] = wv1; ws[w_at + 2u] = wv2; ws[w_at + 3u] = wv3;"
            )
        };
        let (enable, bindings, ws_type, helpers, setup, load_tile, ws_read) = match fmt {
        Vec4Fmt::F32 => (
            "",
            DENSE_BIND.replace("//WT//", "vec4<f32>"),
            "vec4<f32>",
            "",
            dense_setup,
            dense_load("vec4<f32>(0.0)", ""),
            "",
        ),
        Vec4Fmt::F16 => (
            "enable f16;",
            DENSE_BIND.replace("//WT//", "vec4<f16>"),
            "vec4<f16>",
            "",
            dense_setup,
            dense_load("vec4<f16>(0.0h)", ""),
            "vec4<f32>",
        ),
        Vec4Fmt::F16Unpack => (
            "",
            DENSE_BIND.replace("//WT//", "vec2<u32>"),
            "vec4<f32>",
            "fn unpack4(pair: vec2<u32>) -> vec4<f32> { let a = unpack2x16float(pair.x); let b = unpack2x16float(pair.y); return vec4<f32>(a.x, a.y, b.x, b.y); }",
            dense_setup,
            dense_load("vec4<f32>(0.0)", "unpack4"),
            "",
        ),
        Vec4Fmt::Int8F32 => (
            "",
            INT8_BIND.to_string(),
            "vec4<f32>",
            "fn unpack_i8(word: u32, scale: f32) -> vec4<f32> { let s = i32(word); return vec4<f32>(f32(extractBits(s, 0u, 8u)), f32(extractBits(s, 8u, 8u)), f32(extractBits(s, 16u, 8u)), f32(extractBits(s, 24u, 8u))) * scale; }",
            int8_setup.to_string(),
            int8_load("vec4<f32>(0.0)"),
            "",
        ),
        Vec4Fmt::Int8F16 => (
            "enable f16;",
            INT8_BIND.to_string(),
            "vec4<f16>",
            "fn unpack_i8(word: u32, scale: f32) -> vec4<f16> { let s = i32(word); return vec4<f16>(vec4<f32>(f32(extractBits(s, 0u, 8u)), f32(extractBits(s, 8u, 8u)), f32(extractBits(s, 16u, 8u)), f32(extractBits(s, 24u, 8u))) * scale); }",
            int8_setup.to_string(),
            int8_load("vec4<f16>(0.0h)"),
            "vec4<f32>",
        ),
    };
        include_str!("tiled_vec4.wgsl")
            .replace("//ENABLE//", enable)
            .replace("//COLUMNS//", &columns.to_string())
            .replace("//ACROSS//", &across.to_string())
            .replace("//WS_LEN//", &(columns * 9).to_string())
            .replace("//BINDINGS//", &bindings)
            .replace("//WS_TYPE//", ws_type)
            .replace("//HELPERS//", helpers)
            .replace("//SETUP//", &(row_slots + &setup))
            .replace("//LOAD_TILE//", &load_tile)
            .replace("//WS_READ//", ws_read)
    }

    fn gelu_pipeline(
        gpu: &WgpuGpu,
        layout: &wgpu::BindGroupLayout,
    ) -> Option<wgpu::ComputePipeline> {
        pipeline_one(
            gpu,
            layout,
            include_str!("gelu_exact.wgsl"),
            "gelu_exact",
            "gelu-exact",
        )
        .ok()
    }

    fn pipeline_one(
        gpu: &WgpuGpu,
        layout: &wgpu::BindGroupLayout,
        source: &str,
        entry: &str,
        label: &str,
    ) -> Result<wgpu::ComputePipeline, String> {
        Ok(pipeline_many(gpu, &[(layout, source, entry, label)])?
            .into_iter()
            .next()
            .unwrap())
    }

    fn trusted_module(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
        let checks = wgpu::ShaderRuntimeChecks {
            force_loop_bounding: false,
            ..wgpu::ShaderRuntimeChecks::checked()
        };
        // SAFETY: the shaders are part of Trit, not input. Each of their loops
        // counts up to a size or halves a stride, so it ends.
        unsafe {
            device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                },
                checks,
            )
        }
    }

    /// Compiles one or more WGSL compute shaders, using Trit's bundled signed
    /// SM 6.4 DXIL on DirectX 12 (falling back to wgpu's WGSL path if absent,
    /// below SM 6.4, or rejected by the driver) and `VkPipelineCache` on Vulkan.
    pub(super) fn pipeline_many(
        gpu: &WgpuGpu,
        items: &[(&wgpu::BindGroupLayout, &str, &str, &str)],
    ) -> Result<Vec<wgpu::ComputePipeline>, String> {
        #[cfg(test)]
        assert!(
            !SCOPE_LOCK.is_owned_by_current_thread(),
            "compile shaders before `push_scopes`"
        );
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let expanded: Vec<String> = items
            .iter()
            .map(|(_, source, _, _)| shader_source(source))
            .collect();
        let use_dxil = gpu.passthrough && gpu.dx12_caps.is_some_and(|c| c.sm64);
        let pcache = gpu.pipeline_cache.as_ref().map(|(c, _)| c);
        let mut out = Vec::with_capacity(items.len());
        let prof = profile_requested();
        let _lock = SCOPE_LOCK.lock();
        let device = gpu.device();
        let make = |layout: &wgpu::BindGroupLayout,
                    module: &wgpu::ShaderModule,
                    entry: &str,
                    label: &str| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: pcache,
            })
        };
        for ((layout, _, entry, label), source) in items.iter().zip(&expanded) {
            let t0 = prof.then(std::time::Instant::now);
            let mut hit_tag = "wgsl";
            #[cfg(windows)]
            let pipe = if let Some(bc) = use_dxil.then(|| dxil::lookup(source, entry)).flatten() {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let eps = [wgpu::PassthroughShaderEntryPoint {
                    name: (*entry).into(),
                    workgroup_size: (
                        bc.workgroup_size[0],
                        bc.workgroup_size[1],
                        bc.workgroup_size[2],
                    ),
                }];
                let desc = wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some(label),
                    entry_points: std::borrow::Cow::Borrowed(&eps),
                    dxil: Some(std::borrow::Cow::Borrowed(&bc.bytes)),
                    ..Default::default()
                };
                // SAFETY: `bc.bytes` is signed SM 6.4 DXIL built offline from
                // Trit's own WGSL shader; any driver refusal retries WGSL below.
                let module = unsafe { device.create_shader_module_passthrough(desc) };
                let p = make(layout, &module, entry, label);
                if pollster::block_on(scope.pop()).is_none() {
                    hit_tag = "dxil";
                    Some(p)
                } else {
                    hit_tag = "wgsl-fallback";
                    None
                }
            } else {
                None
            };
            #[cfg(not(windows))]
            let pipe: Option<wgpu::ComputePipeline> = {
                let _ = use_dxil;
                None
            };
            let pipe = match pipe {
                Some(p) => p,
                None => {
                    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let module = trusted_module(device, label, source);
                    let p = make(layout, &module, entry, label);
                    if let Some(error) = pollster::block_on(scope.pop()) {
                        return Err(format!("{label} shader: {error}"));
                    }
                    p
                }
            };
            if let Some(t0) = t0 {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                crate::log(&format!("gpu compile {label} [{hit_tag}] {ms:.1} ms"));
            }
            out.push(pipe);
        }
        if pcache.is_some() {
            gpu.cache_dirty.store(true, Ordering::Relaxed);
            gpu.save_cache();
        }
        Ok(out)
    }

    /// The compute pipeline of a shader. Every shader comes through here, and
    /// must keep two rules, because the checks that wgpu adds for them are off:
    ///
    /// - It writes workgroup memory before it reads it. The zeros that wgpu
    ///   writes first kept the DirectX 12 compiler busy for more than a minute
    ///   for each of three shaders: a load of Parakeet Redux took 219 s, and
    ///   takes 1.5 s without them.
    /// - Every loop ends. The counter that wgpu puts into each loop took 5 % of
    ///   the time of Parakeet TDT v3 and 20 % of Whisper small.en (Vulkan).
    ///
    /// The checks of buffer indexes stay: sizes come from model files.
    #[cfg(test)]
    pub(crate) fn pipeline(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        source: &str,
        entry: &str,
        label: &str,
    ) -> Result<wgpu::ComputePipeline, String> {
        assert!(
            !SCOPE_LOCK.is_owned_by_current_thread(),
            "{label}: compile this shader before `push_scopes`"
        );
        let source = shader_source(source);
        let _lock = SCOPE_LOCK.lock();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = trusted_module(device, label, &source);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        match pollster::block_on(scope.pop()) {
            Some(error) => Err(format!("{label} shader: {error}")),
            None => Ok(pipeline),
        }
    }

    /// Writes a line that ends with `//for 0..4` or `//for 8 4 2` once for each
    /// of the numbers, with the number in place of `$`. The values of a lane are
    /// then in registers: with an array and a loop, the attention of Whisper took
    /// 1.4 times as long.
    fn written_out(source: &str) -> String {
        let mut out = String::with_capacity(2 * source.len());
        for line in source.lines() {
            let Some((line, numbers)) = line.split_once("//for ") else {
                out.extend([line, "\n"]);
                continue;
            };
            let numbers: Vec<u32> = match numbers.trim().split_once("..") {
                Some((from, to)) => (from.parse().unwrap()..to.parse().unwrap()).collect(),
                None => (numbers.split_whitespace())
                    .map(|n| n.parse().unwrap())
                    .collect(),
            };
            for number in numbers {
                out.extend([&line.replace('$', &number.to_string()), "\n"]);
            }
        }
        out
    }

    /// `TILE`, `FLAG_BIAS`, and `FLAG_RELU` for every product shader.
    /// An `enable` line stays first: WGSL rejects a declaration before it.
    pub(super) fn shader_source(body: &str) -> String {
        let mut body = written_out(body);
        if ["add_half8(", "better(", "better4("]
            .iter()
            .any(|name| body.contains(name))
        {
            body = include_str!("shaders/common.wgsl").to_string() + &body;
        }
        let prelude = format!(
        "const TILE: u32 = {TILE}u;\nconst FLAG_BIAS: u32 = {FLAG_BIAS}u;\nconst FLAG_RELU: u32 = {FLAG_RELU}u;\n"
    );
        let body = body.as_str();
        if let Some(rest) = body.strip_prefix("enable ") {
            let end = rest
                .find('\n')
                .map(|index| index + "enable ".len() + 1)
                .unwrap_or(body.len());
            let (head, tail) = body.split_at(end);
            format!("{head}{prelude}{tail}")
        } else {
            format!("{prelude}{body}")
        }
    }

    fn bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        buffers: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: u32::try_from(binding).expect("bind group"),
                resource: buffer.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    }

    struct Unmap<'a>(&'a wgpu::Buffer);

    impl Drop for Unmap<'_> {
        fn drop(&mut self) {
            self.0.unmap();
        }
    }

    /// Maps the first `bytes` of `staging` after the last submission, waits at
    /// most `READBACK_LIMIT`, and gives the mapped bytes to `read`. A buffer
    /// that mapped is unmapped again, also on an error. `what` names the read
    /// in its errors.
    pub(crate) fn read_mapped<T>(
        staging: &wgpu::Buffer,
        bytes: u64,
        what: &str,
        read: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Result<T, String> {
        read_mapped_on(Gpu::get()?.wgpu().device(), staging, bytes, what, read)
    }
    fn read_mapped_on<T>(
        device: &wgpu::Device,
        staging: &wgpu::Buffer,
        bytes: u64,
        what: &str,
        read: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Result<T, String> {
        let slice = staging.slice(..bytes);
        let (send, recv) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        wait_on(device, what)?;
        recv.try_recv()
            .map_err(|_| format!("{what} did not complete"))?
            .map_err(|error| format!("{what}: {error}"))?;
        let _unmap = Unmap(staging);
        let view = slice
            .get_mapped_range()
            .map_err(|error| format!("{what}: {error}"))?;
        let value = read(&view);
        drop(view);
        value
    }

    /// Copies `cells` `f32` values directly from the mapped staging buffer into a
    /// pooled [`Buf`] without an intermediate heap allocation.
    pub(crate) fn read_buf(
        staging: &wgpu::Buffer,
        bytes: u64,
        cells: usize,
    ) -> Result<Buf, String> {
        read_buf_on(Gpu::get()?.wgpu().device(), staging, bytes, cells)
    }
    fn read_buf_on(
        device: &wgpu::Device,
        staging: &wgpu::Buffer,
        bytes: u64,
        cells: usize,
    ) -> Result<Buf, String> {
        read_mapped_on(device, staging, bytes, "gpu readback", |view| {
            let values: &[f32] =
                bytemuck::try_cast_slice(view).map_err(|error| format!("gpu readback: {error}"))?;
            if values.len() != cells {
                return Err(format!(
                    "gpu readback read {} values, expected {cells}",
                    values.len()
                ));
            }
            let mut out = Buf::scratch(cells);
            out.copy_from_slice(values);
            Ok(out)
        })
    }

    #[cfg(test)]
    mod tests {
        use super::MatKind;
        use super::{test_gpu, Layer, Upload};

        fn lcg(state: &mut u64) -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            bits * 2.0 - 1.0
        }

        use crate::cpu::tensors::{f16_to_f32 as f16_bits_to_f32, f32_to_f16 as f32_to_f16_bits};

        fn cpu_gemm(
            x: &[f32],
            w: &[f32],
            bias: Option<&[f32]>,
            m: usize,
            n: usize,
            k: usize,
            relu: bool,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for i in 0..k {
                        acc += f64::from(x[r * k + i]) * f64::from(w[c * k + i]);
                    }
                    let mut v = acc as f32;
                    if let Some(b) = bias {
                        v += b[c];
                    }
                    if relu && v < 0.0 {
                        v = 0.0;
                    }
                    out[r * n + c] = v;
                }
            }
            out
        }

        fn cpu_ternary(
            x: &[f32],
            codes: &[u32],
            scales: &[f32],
            bias: Option<&[f32]>,
            (m, n, k): (usize, usize, usize),
            relu: bool,
        ) -> Vec<f32> {
            let words = k / 16;
            let groups = k / 128;
            let mut xq = vec![0.0f32; m * k];
            for r in 0..m {
                for g in 0..groups {
                    let base = r * k + g * 128;
                    let mut peak = 0.0f32;
                    for i in 0..128 {
                        peak = peak.max(x[base + i].abs());
                    }
                    let scale = if peak > 0.0 { peak / 127.0 } else { 1.0 };
                    let inv = 1.0 / scale;
                    for i in 0..128 {
                        let q = (x[base + i] * inv).round().clamp(-127.0, 127.0);
                        xq[base + i] = q * scale;
                    }
                }
            }
            let mut out = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for wi in 0..words {
                        let word = codes[c * words + wi];
                        let scale = f64::from(scales[c * groups + wi / 8]);
                        for b in 0..16 {
                            let code = ((word >> (b * 2)) & 3) as i32 - 1;
                            acc += f64::from(xq[r * k + wi * 16 + b]) * f64::from(code) * scale;
                        }
                    }
                    let mut v = acc as f32;
                    if let Some(b) = bias {
                        v += b[c];
                    }
                    if relu && v < 0.0 {
                        v = 0.0;
                    }
                    out[r * n + c] = v;
                }
            }
            out
        }

        fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
            assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
            let mut worst = 0.0f32;
            let mut worst_at = 0usize;
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(g.is_finite(), "{tag}: non-finite output {g} at {i}");
                let diff = (g - w).abs();
                if diff > worst {
                    worst = diff;
                    worst_at = i;
                }
            }
            assert!(
                worst <= tol,
                "{tag}: max abs diff {worst} > {tol} at {worst_at} (got={}, want={})",
                got[worst_at],
                want[worst_at]
            );
        }

        #[test]
        fn wgsl_gelu_and_ffn_pair_match_cpu_bit_for_bit() {
            let _guard = super::test_lock();
            let required = std::env::var_os("TRIT_TEST_REQUIRE_GELU").is_some();
            let Some(gpu) = test_gpu(required) else {
                return;
            };
            let Some(gelu_pipe) = gpu.gelu_pipeline() else {
                assert!(
                    !required,
                    "expected the fused GELU pipeline on {}",
                    gpu.path
                );
                super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);
                let fc1 = crate::cpu::gemm::Dense::deferred_f32_for_test(
                    vec![0.25; 64 * 32],
                    None,
                    64,
                    32,
                )
                .unwrap();
                let fc2 = crate::cpu::gemm::Dense::deferred_f32_for_test(
                    vec![0.125; 16 * 64],
                    None,
                    16,
                    64,
                )
                .unwrap();
                let mut x = crate::cpu::buf::Buf::scratch(64 * 32);
                x.fill(0.5);
                let out = fc1.forward_gelu_pair(&fc2, &x, 64, crate::layers::Gelu::Exact);
                assert_eq!(out.len(), 64 * 16);
                assert_eq!(super::FAILURES.load(std::sync::atomic::Ordering::SeqCst), 0);
                return;
            };
            if crate::cpu::fgemm::level() == crate::cpu::fgemm::Level::Scalar {
                assert!(!required, "expected a SIMD reference");
                return;
            }

            // 1. Direct bit-for-bit check across special floats, subnormals, -14..-11 FTZ transition,
            //    dense [-25, 25] sweep, and every mantissa in [-2.0, -1.0) and [1.0, 2.0).
            let mut cases: Vec<f32> = vec![
                0.0,
                -0.0,
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
                f32::from_bits(1),
                f32::from_bits(0x8000_0001),
                f32::from_bits(0x007f_ffff),
                f32::from_bits(0x807f_ffff),
                1e-38,
                -1e-38,
                1e-30,
                -1e-30,
                1e38,
                -1e38,
                f32::MAX,
                f32::MIN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ];
            // Dense sweep around [-14.0, -11.0] where exp clamps at -87.3 and t*e crosses subnormal.
            for i in 0..500_000 {
                cases.push(-14.0 + (i as f32) * (3.0 / 500_000.0));
            }
            // Dense sweep across [-25.0, 25.0].
            for i in 0..500_000 {
                cases.push(-25.0 + (i as f32) * (50.0 / 500_000.0));
            }
            // Strided sweep across ALL normal float bit patterns (every 257th normal float, positive & negative).
            let mut raw = 0x0080_0000u32;
            while raw < 0x7f80_0000u32 {
                cases.push(f32::from_bits(raw));
                cases.push(f32::from_bits(raw | 0x8000_0000));
                raw = raw.saturating_add(2111);
            }

            let mut cpu = cases.clone();
            crate::cpu::activation::gelu(&mut cpu);

            let got = gpu.run_gelu(gelu_pipe, &cases).expect("gelu readback");
            let mut mismatches = 0usize;
            let mut detail = String::new();
            for (idx, ((&inp, &g), &c)) in cases.iter().zip(got.iter()).zip(&cpu).enumerate() {
                if c.is_nan() {
                    assert!(
                        g.is_nan(),
                        "expected NaN at {idx} for input {inp:?}, got {g:?}"
                    );
                } else if g.to_bits() != c.to_bits() {
                    if mismatches < 10 {
                        use std::fmt::Write as _;
                        let _ = writeln!(
                        detail,
                        "mismatch #{mismatches} at idx={idx} in={inp:e} ({:#010x}): gpu={g:e} ({:#010x}) vs cpu={c:e} ({:#010x}), ulp={}",
                        inp.to_bits(),
                        g.to_bits(),
                        c.to_bits(),
                        g.to_bits().abs_diff(c.to_bits())
                    );
                    }
                    mismatches += 1;
                }
            }
            assert_eq!(
                mismatches,
                0,
                "{mismatches} of {} GELU values differed in bits:\n{detail}",
                cases.len()
            );

            // 2. End-to-end `forward_gelu_pair` vs `fc1 -> cpu::gelu -> fc2` must produce 0 bit diffs.
            let mut seed = 0xfeed_face_cafe_beefu64;
            let (rows, k, mid, out_n) = (65usize, 128usize, 256usize, 96usize);
            let x: Vec<f32> = (0..rows * k).map(|_| lcg(&mut seed) * 6.0).collect();
            let w1_bits: Vec<u16> = (0..mid * k)
                .map(|_| f32_to_f16_bits(lcg(&mut seed) * 1.5))
                .collect();
            let b1: Vec<f32> = (0..mid).map(|_| lcg(&mut seed) * 4.0 - 6.0).collect();
            let w2_bits: Vec<u16> = (0..out_n * mid)
                .map(|_| f32_to_f16_bits(lcg(&mut seed)))
                .collect();
            let b2: Vec<f32> = (0..out_n).map(|_| lcg(&mut seed)).collect();
            let fc1 = Layer::f16_bits(mid, k, &w1_bits, Some(&b1), Upload::AtLoad).unwrap();
            let fc2 = Layer::f16_bits(out_n, mid, &w2_bits, Some(&b2), Upload::AtLoad).unwrap();

            let mut hidden = fc1.forward(&x, rows, false).unwrap();
            crate::cpu::activation::gelu(&mut hidden);
            let separate = fc2.forward(&hidden, rows, false).unwrap();
            let fused = fc1.forward_gelu_pair(&fc2, &x, rows).unwrap();
            assert_eq!(fused.len(), separate.len());
            for (i, (&a, &b)) in fused.iter().zip(separate.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "ffn pair bit mismatch at {i}: fused={a} ({:#010x}) vs separate={b} ({:#010x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }

        #[test]
        fn gelu_self_test_matches_enabled_pipeline() {
            let _guard = super::test_lock();
            let Some(gpu) = test_gpu(false) else { return };
            if let Some(pipe) = gpu.gelu_pipeline() {
                assert!(gpu.check_gelu(pipe));
            }
        }

        #[test]
        fn layer_releases_weight_bytes() {
            let _guard = super::test_lock();
            let Some(gpu) = test_gpu(false) else { return };
            let bytes = || gpu.weight_bytes.load(super::Ordering::Relaxed);
            let start = bytes();
            let layer = Layer::f32(2, 4, &[1.; 8], Some(&[0.; 2]), Upload::AtLoad).unwrap();
            assert_eq!(bytes(), start + 40);
            drop(layer);
            assert_eq!(bytes(), start);
        }

        #[test]
        fn large_uploads_reuse_only_completed_mappings() {
            let _guard = super::test_lock();
            let Some(gpu) = test_gpu(false) else { return };
            let width = 64;
            let mut weight = vec![0.0_f32; width];
            weight[width - 1] = 1.0;
            let layer = Layer::f32(1, width, &weight, None, Upload::AtLoad).unwrap();
            for (index, rows) in [4095, 4096, 8192, 4097, 4096].into_iter().enumerate() {
                if index == 4 {
                    gpu.trim();
                }
                let mut input = vec![0.0; rows * width];
                for (row_index, row) in input.chunks_exact_mut(width).enumerate() {
                    row[width - 1] = (row_index + index) as f32;
                }
                let out = layer.forward(&input, rows, false).unwrap();
                assert_eq!(out.len(), rows);
                assert!(out
                    .iter()
                    .enumerate()
                    .all(|(row, &value)| value == (row + index) as f32));
            }
        }

        /// Each width on a new device, which has no shader yet. The first product
        /// with a width that is no multiple of 4 never ended: every call of
        /// Moonshine, whose first convolution has 127 columns.
        #[test]
        fn the_first_product_of_a_device_ends() {
            let _lock = super::test_lock();
            if test_gpu(false).is_none() {
                return;
            }
            for k in [1usize, 4, 127, 128] {
                for f16 in [false, true] {
                    let (done, ended) = std::sync::mpsc::channel();
                    std::thread::spawn(move || {
                        let gpu = super::WgpuGpu::open().unwrap();
                        let n = 3;
                        let weights = match f16 {
                            true => {
                                gpu.upload("test", bytemuck::cast_slice(&vec![0x3c00u16; n * k]))
                            }
                            false => gpu.upload("test", bytemuck::cast_slice(&vec![1f32; n * k])),
                        };
                        let layer = Layer {
                            weight_bytes: 0,
                            kind: match f16 {
                                true => super::Kind::F16(weights.unwrap()),
                                false => super::Kind::F32(weights.unwrap()),
                            },
                            n: n as u32,
                            k: k as u32,
                            bias: None,
                        };
                        let y = gpu.forward(&layer, &vec![1.0; 2 * k], 2, false, None);
                        let _ = done.send(y.map(|y| y.to_vec()));
                    });
                    let y = ended.recv_timeout(std::time::Duration::from_secs(60));
                    let y = y.unwrap_or_else(|_| panic!("{k} columns, f16 {f16}: no end"));
                    assert_eq!(y.unwrap(), vec![k as f32; 6], "{k} columns, f16 {f16}");
                }
            }
        }

        #[test]
        fn gpu_pipelines_and_edge_shapes() {
            let _guard = super::test_lock();
            let Some(gpu) = test_gpu(false) else { return };
            for kind in [MatKind::F32, MatKind::F16, MatKind::Int8] {
                for columns in [64, 32] {
                    let tiled = gpu.tiled(kind, columns);
                    assert!(tiled.is_some(), "{kind:?}, {columns} columns");
                }
            }
            assert!(
                gpu.quantize_pipeline().is_some(),
                "quantize_group128 failed to compile"
            );
            assert!(
                gpu.ternary_tiled_pipeline().is_some(),
                "tiled_ternary failed to compile"
            );
            // A single +1 weight selects the activation that quantizes to zero.
            let mut x = [0.0; 128];
            x[0] = 127.0;
            x[1] = 0.25;
            let mut codes = [0x5555_5555; 8];
            codes[0] = 0x5555_5559;
            let layer = Layer::ternary(1, 128, &codes, &[1.0], None).expect("ternary layer");
            let fallback = gpu.forward(&layer, &x, 1, false, None).expect("fallback");
            assert_eq!(&*fallback, &[0.0]);

            let mut seed = 0x51a7_cafe_1234_5678u64;
            // Mix of k % 4 == 0 (vec4 path) and k % 4 != 0 (64x64 fallback) with odd m, n.
            let shapes = [
                (1, 1, 1),
                (7, 17, 3),
                (31, 63, 31),
                (32, 64, 32),
                (33, 65, 36),
                (63, 65, 127),
                (65, 131, 128),
                (13, 29, 4),
            ];
            for (m, n, k) in shapes {
                let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
                let w: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
                let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.5).collect();
                let w_bits: Vec<u16> = w.iter().map(|&v| f32_to_f16_bits(v)).collect();
                let w_f16: Vec<f32> = w_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();

                for use_bias in [false, true] {
                    let b_opt = use_bias.then_some(bias.as_slice());
                    let l32 = Layer::f32(n, k, &w, b_opt, Upload::AtLoad).expect("f32 layer");
                    let l16 =
                        Layer::f16_bits(n, k, &w_bits, b_opt, Upload::AtLoad).expect("f16 layer");
                    for relu in [false, true] {
                        let tag = format!("m={m} n={n} k={k} bias={use_bias} relu={relu}");
                        let got32 = l32.forward(&x, m, relu).expect("f32 forward");
                        let want32 = cpu_gemm(&x, &w, b_opt, m, n, k, relu);
                        assert_close(&got32, &want32, 2e-3, &format!("f32 {tag}"));

                        let got16 = l16.forward(&x, m, relu).expect("f16 forward");
                        let want16 = cpu_gemm(&x, &w_f16, b_opt, m, n, k, relu);
                        assert_close(&got16, &want16, 5e-3, &format!("f16 {tag}"));
                    }
                }
            }

            // Zero and -0.0 rows + pool reuse with different data of the same shape.
            let (m, n, k) = (33, 65, 128);
            let zeros = vec![-0.0f32; m * k];
            let ones = vec![1.0f32; n * k];
            let l32 = Layer::f32(n, k, &ones, None, Upload::AtLoad).expect("zero f32");
            let got = l32.forward(&zeros, m, true).expect("zero forward");
            assert_close(&got, &vec![0.0; m * n], 1e-6, "neg-zero f32");

            // Int8 edge shapes covering both tiled_vec4_32 (small M*N) and group 32 / 128.
            for (m, n, k, group) in [
                (1, 1, 32, 32),
                (31, 63, 64, 32),
                (33, 65, 128, 32),
                (33, 65, 128, 128),
                (65, 131, 256, 128),
            ] {
                let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
                let codes: Vec<i8> = (0..n * k)
                    .map(|_| (lcg(&mut seed) * 127.0).round().clamp(-127.0, 127.0) as i8)
                    .collect();
                let groups = k / group;
                let scales: Vec<f32> = (0..n * groups)
                    .map(|_| lcg(&mut seed).abs() * 0.1 + 0.01)
                    .collect();
                let mut w_ref = vec![0.0f32; n * k];
                let int8_f16 = gpu.tiled(MatKind::Int8, 64).is_some_and(|tiled| tiled.half);
                for c in 0..n {
                    for i in 0..k {
                        let v = f32::from(codes[c * k + i]) * scales[c * groups + i / group];
                        w_ref[c * k + i] = if int8_f16 {
                            f16_bits_to_f32(f32_to_f16_bits(v))
                        } else {
                            v
                        };
                    }
                }
                let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.5).collect();
                for use_bias in [false, true] {
                    let b_opt = use_bias.then_some(bias.as_slice());
                    let l8 = Layer::int8_bytes(n, k, group, &codes, &scales, b_opt, Upload::AtLoad)
                        .expect("int8 layer");
                    for relu in [false, true] {
                        let tag =
                            format!("int8 g={group} m={m} n={n} k={k} bias={use_bias} relu={relu}");
                        let got = l8.forward(&x, m, relu).expect("int8 forward");
                        let want = cpu_gemm(&x, &w_ref, b_opt, m, n, k, relu);
                        assert_close(&got, &want, 5e-3, &tag);
                    }
                }
            }

            // Ternary edge shapes, all-zero row (peak == 0), and repeated pooled calls.
            for (m, n, k) in [
                (1, 1, 128),
                (31, 63, 128),
                (32, 64, 256),
                (33, 65, 384),
                (65, 131, 256),
            ] {
                let mut x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 2.0).collect();
                // Force first row to all zeros to test peak == 0 -> scale = 1 path.
                for v in &mut x[..k] {
                    *v = 0.0;
                }
                let words = k / 16;
                let groups = k / 128;
                let mut codes = vec![0u32; n * words];
                for word in &mut codes {
                    let mut packed = 0u32;
                    for b in 0..16 {
                        let r = ((lcg(&mut seed) + 1.0) * 1.5) as u32;
                        let code = r.min(2);
                        packed |= code << (b * 2);
                    }
                    *word = packed;
                }
                let scales: Vec<f32> = (0..n * groups)
                    .map(|_| lcg(&mut seed).abs() + 0.05)
                    .collect();
                let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();

                for use_bias in [false, true] {
                    let b_opt = use_bias.then_some(bias.as_slice());
                    let lt = Layer::ternary(n, k, &codes, &scales, b_opt).expect("ternary layer");
                    for relu in [false, true] {
                        let tag = format!("ternary m={m} n={n} k={k} bias={use_bias} relu={relu}");
                        let got = lt.forward(&x, m, relu).expect("ternary forward");
                        let want = cpu_ternary(&x, &codes, &scales, b_opt, (m, n, k), relu);
                        assert_close(&got, &want, 5e-2, &tag);
                    }
                }
            }
        }

        #[test]
        fn deferred_upload_and_limit_guards() {
            use std::sync::atomic::Ordering;
            let _guard = super::test_lock();
            let Some(gpu) = test_gpu(false) else { return };
            super::FAILURES.store(0, Ordering::SeqCst);

            // 1. Storage and staging limit checks reject oversized shapes before allocation.
            let over = gpu
                .device
                .limits()
                .max_storage_buffer_binding_size
                .min(gpu.device.limits().max_buffer_size)
                .saturating_add(4);
            assert!(gpu.check_storage_bytes(over, "oversized").is_err());
            assert!(gpu
                .check_staging_bytes(
                    gpu.device.limits().max_buffer_size.saturating_add(1),
                    "oversized"
                )
                .is_err());

            // 2. Deferred upload (`rows = 64 >= MIN_ROWS`) uploads once and matches CPU output.
            let mut seed = 0x1357_9bdf_2468_ace0u64;
            let (rows, k, mid, out_n) = (64usize, 32usize, 48usize, 24usize);
            let x_vec: Vec<f32> = (0..rows * k).map(|_| lcg(&mut seed)).collect();
            let w1: Vec<f32> = (0..mid * k).map(|_| lcg(&mut seed) * 0.5).collect();
            let b1: Vec<f32> = (0..mid).map(|_| lcg(&mut seed) * 0.25).collect();
            let w2: Vec<f32> = (0..out_n * mid).map(|_| lcg(&mut seed) * 0.5).collect();
            let b2: Vec<f32> = (0..out_n).map(|_| lcg(&mut seed) * 0.25).collect();

            let d1 = crate::cpu::gemm::Dense::deferred_f32_for_test(
                w1.clone(),
                Some(b1.clone()),
                mid,
                k,
            )
            .unwrap();
            let d2 = crate::cpu::gemm::Dense::deferred_f32_for_test(
                w2.clone(),
                Some(b2.clone()),
                out_n,
                mid,
            )
            .unwrap();

            let got_single = d1.forward(&x_vec, rows);
            let want_single = cpu_gemm(&x_vec, &w1, Some(&b1), rows, mid, k, false);
            assert_close(&got_single, &want_single, 2e-3, "deferred forward");

            let mut x_buf = crate::cpu::buf::Buf::scratch(x_vec.len());
            x_buf.copy_from_slice(&x_vec);
            let got_pair = d1.forward_gelu_pair(&d2, &x_buf, rows, crate::layers::Gelu::Exact);
            let mut want_mid = want_single.clone();
            crate::cpu::activation::gelu(&mut want_mid);
            let want_pair = cpu_gemm(&want_mid, &w2, Some(&b2), rows, out_n, mid, false);
            assert_close(&got_pair, &want_pair, 3e-3, "deferred gelu pair");
            assert_eq!(super::FAILURES.load(Ordering::SeqCst), 0);

            // 3. A failed deferred upload falls back to CPU and attempts upload only once.
            let failing = crate::cpu::gemm::Dense::deferred_f32_for_test(
                w1.clone(),
                Some(b1.clone()),
                mid,
                k,
            )
            .unwrap();
            let before_attempts = super::SIMULATED_UPLOAD_ATTEMPTS.load(Ordering::SeqCst);
            super::FAIL_THREAD_UPLOAD.with(|flag| flag.set(true));
            for call in 0..5 {
                let fallback = failing.forward(&x_vec, rows);
                let want = cpu_gemm(&x_vec, &w1, Some(&b1), rows, mid, k, false);
                assert_close(
                    &fallback,
                    &want,
                    1e-5,
                    &format!("failed deferred call {call}"),
                );
                assert_eq!(
                    super::SIMULATED_UPLOAD_ATTEMPTS.load(Ordering::SeqCst) - before_attempts,
                    1,
                    "failed deferred layer attempted upload more than once on call {call}"
                );
            }
            // A healthy GPU call resets `FAILURES` back to 0.
            let recovered = d1.forward(&x_vec, rows);
            assert_close(&recovered, &want_single, 2e-3, "recovered gpu call");
            assert_eq!(super::FAILURES.load(Ordering::SeqCst), 0);
        }

        #[test]
        fn check_adapter_info_rejects_software_adapters() {
            let mut cpu = wgpu::AdapterInfo::new(wgpu::DeviceType::Cpu, wgpu::Backend::Dx12);
            cpu.name = "Microsoft Basic Render Driver".into();
            assert_eq!(
                super::check_adapter_info(&cpu),
                Err("software adapter only (Microsoft Basic Render Driver, Dx12)".into())
            );

            for device_type in [
                wgpu::DeviceType::DiscreteGpu,
                wgpu::DeviceType::IntegratedGpu,
                wgpu::DeviceType::VirtualGpu,
            ] {
                let info = wgpu::AdapterInfo::new(device_type, wgpu::Backend::Vulkan);
                assert!(
                    super::check_adapter_info(&info).is_ok(),
                    "expected {device_type:?} to pass"
                );
            }
        }

        #[test]
        fn gpu_int8_matches_cpu() {
            let _guard = super::test_lock();
            let Some(gpu) = test_gpu(false) else { return };
            assert!(
                gpu.tiled(MatKind::Int8, 64).is_some(),
                "tiled_int8 failed to compile"
            );
            super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);

            let round_f16 = |w: &[f32]| -> Vec<f32> {
                w.iter()
                    .map(|&v| crate::cpu::tensors::f16_to_f32(crate::cpu::tensors::f32_to_f16(v)))
                    .collect()
            };
            let f32_fallback = super::pipeline(
                &gpu.device,
                &gpu.ternary_layout,
                &super::wgsl_tiled_vec4(super::Vec4Fmt::Int8F32, 64),
                "gemm",
                "tiled-int8-test",
            )
            .expect("tiled_int8 f32 fallback failed to compile");

            let mut seed = 0x71a8_c0de_f00d_beefu64;
            for &(group, m, n, k) in &[
                (32usize, 37usize, 100usize, 256usize),
                (128, 37, 100, 256),
                (32, 19, 37, 32),
            ] {
                let groups = k / group;
                let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 2.0).collect();
                let codes: Vec<i8> = (0..n * k)
                    .map(|i| {
                        if i == 0 {
                            -128
                        } else if i == 1 {
                            127
                        } else {
                            ((lcg(&mut seed) * 127.0).round() as i32).clamp(-128, 127) as i8
                        }
                    })
                    .collect();
                let scales: Vec<f32> = (0..n * groups)
                    .map(|_| lcg(&mut seed).abs() * 0.1 + 1e-3)
                    .collect();
                let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.5).collect();
                let words: Vec<u32> = codes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
                    .collect();
                let w_f32: Vec<f32> = (0..n * k)
                    .map(|idx| {
                        let row = idx / k;
                        let col = idx % k;
                        f32::from(codes[idx]) * scales[row * groups + col / group]
                    })
                    .collect();
                let w_active = if gpu.tiled(MatKind::Int8, 64).is_some_and(|tiled| tiled.half) {
                    round_f16(&w_f32)
                } else {
                    w_f32.clone()
                };

                for use_bias in [false, true] {
                    let b_opt = use_bias.then_some(bias.as_slice());
                    let l_bytes =
                        Layer::int8_bytes(n, k, group, &codes, &scales, b_opt, Upload::AtLoad)
                            .expect("int8_bytes layer");
                    let l_words =
                        Layer::int8_words(n, k, group, &words, &scales, b_opt, Upload::AtLoad)
                            .expect("int8_words layer");
                    for relu in [false, true] {
                        let tag =
                            format!("int8 g={group} m={m} n={n} k={k} bias={use_bias} relu={relu}");
                        let want = cpu_gemm(&x, &w_active, b_opt, m, n, k, relu);
                        let got_bytes = l_bytes.forward(&x, m, relu).expect("int8 bytes forward");
                        assert_close(&got_bytes, &want, 2e-3, &format!("bytes {tag}"));
                        let got_words = l_words.forward(&x, m, relu).expect("int8 words forward");
                        assert_close(&got_words, &want, 2e-3, &format!("words {tag}"));

                        // Also exercise the f32 fallback (`tiled_int8.wgsl`) explicitly.
                        let want_f32 = cpu_gemm(&x, &w_f32, b_opt, m, n, k, relu);
                        let (codes_buf, scales_buf, group_shift) = match &l_words.kind {
                            super::Kind::Int8 {
                                codes,
                                scales,
                                group_shift,
                            } => (codes, scales, *group_shift),
                            _ => unreachable!(),
                        };
                        let x_buf = gpu.upload("test-int8-x", bytemuck::cast_slice(&x)).unwrap();
                        let y_bytes = (m * n * 4) as u64;
                        let y_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("test-int8-y"),
                            size: y_bytes,
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                            mapped_at_creation: false,
                        });
                        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("test-int8-staging"),
                            size: y_bytes.max(256),
                            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        let f32_params = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("test-int8-f32-params"),
                            size: 256,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        let flags = u32::from(use_bias) * super::FLAG_BIAS
                            + u32::from(relu) * super::FLAG_RELU
                            + ((group_shift & 0xf) << 2);
                        gpu.queue.write_buffer(
                            &f32_params,
                            0,
                            bytemuck::bytes_of(&super::Params {
                                m: m as u32,
                                n: n as u32,
                                k: k as u32,
                                flags,
                            }),
                        );
                        let bind = super::bind_group(
                            &gpu.device,
                            &gpu.ternary_layout,
                            "test-int8-f32",
                            &[
                                &x_buf,
                                codes_buf,
                                scales_buf,
                                &y_buf,
                                l_words.bias.as_ref().unwrap_or(&gpu.dummy),
                                &f32_params,
                            ],
                        );
                        let mut enc = gpu
                            .device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                        {
                            let mut pass =
                                enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                            pass.set_pipeline(&f32_fallback);
                            pass.set_bind_group(0, &bind, &[]);
                            pass.dispatch_workgroups(
                                (n as u32).div_ceil(super::VEC4_TILE.1),
                                (m as u32).div_ceil(super::VEC4_TILE.0),
                                1,
                            );
                        }
                        enc.copy_buffer_to_buffer(&y_buf, 0, &staging, 0, y_bytes);
                        gpu.flush_uploads();
                        gpu.queue.submit([enc.finish()]);
                        let got_f32 = super::read_buf(&staging, y_bytes, m * n).unwrap();
                        assert_close(&got_f32, &want_f32, 2e-3, &format!("f32 fallback {tag}"));
                    }
                }
            }

            // Verify `Int8` CPU pack -> `unpack_row_major_i8()` -> `Layer::int8_words`
            // and fused `forward_gelu_pair` across both group=32 and group=128.
            let (m, n1, k1, n2) = (37usize, 128usize, 256usize, 96usize);
            let x: Vec<f32> = (0..m * k1).map(|_| lcg(&mut seed)).collect();
            let w1_f32: Vec<f32> = (0..n1 * k1).map(|_| lcg(&mut seed)).collect();
            let b1: Vec<f32> = (0..n1).map(|_| lcg(&mut seed) * 0.5).collect();
            let w2_codes: Vec<i8> = (0..n2 * n1)
                .map(|_| ((lcg(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8)
                .collect();
            let w2_scales: Vec<f32> = (0..n2 * (n1 / 32))
                .map(|_| lcg(&mut seed).abs() * 0.1 + 1e-3)
                .collect();
            let b2: Vec<f32> = (0..n2).map(|_| lcg(&mut seed) * 0.25).collect();

            let cpu_i8_128 = crate::cpu::int8::Int8::quantize(n1, k1, |r, dst| {
                dst.copy_from_slice(&w1_f32[r * k1..(r + 1) * k1]);
            });
            let (w1_words, s1) = cpu_i8_128.unpack_row_major_i8();
            let w1_dequant = if gpu.tiled(MatKind::Int8, 64).is_some_and(|tiled| tiled.half) {
                round_f16(&cpu_i8_128.dequant_f32())
            } else {
                cpu_i8_128.dequant_f32()
            };
            let l1 = Layer::int8_words(
                n1,
                k1,
                cpu_i8_128.group(),
                &w1_words,
                &s1,
                Some(&b1),
                Upload::AtLoad,
            )
            .unwrap();

            let cpu_i8_32 = crate::cpu::int8::Int8::from_q8_0(n2, n1, &w2_codes, &w2_scales);
            let (w2_words, s2) = cpu_i8_32.unpack_row_major_i8();
            let w2_dequant = if gpu.tiled(MatKind::Int8, 64).is_some_and(|tiled| tiled.half) {
                round_f16(&cpu_i8_32.dequant_f32())
            } else {
                cpu_i8_32.dequant_f32()
            };
            let l2 = Layer::int8_words(
                n2,
                n1,
                cpu_i8_32.group(),
                &w2_words,
                &s2,
                Some(&b2),
                Upload::AtLoad,
            )
            .unwrap();

            let mut want_mid = cpu_gemm(&x, &w1_dequant, Some(&b1), m, n1, k1, false);
            crate::cpu::activation::gelu(&mut want_mid);
            let want_out = cpu_gemm(&want_mid, &w2_dequant, Some(&b2), m, n2, n1, false);

            let got_mid = l1.forward(&x, m, false).expect("l1 forward");
            let mut sep_mid = got_mid.to_vec();
            crate::cpu::activation::gelu(&mut sep_mid);
            let got_sep = l2.forward(&sep_mid, m, false).expect("l2 forward");
            assert_close(&got_sep, &want_out, 3e-3, "int8 separate chain");

            if gpu.gelu_pipeline().is_some() {
                let got_fused = l1
                    .forward_gelu_pair(&l2, &x, m)
                    .expect("int8 forward_gelu_pair");
                assert_close(&got_fused, &want_out, 3e-3, "int8 forward_gelu_pair");
            }
            assert_eq!(super::FAILURES.load(std::sync::atomic::Ordering::SeqCst), 0);
        }

        /// Verifies every Whisper and Cohere decoder/encoder WGSL shader compiles
        /// cleanly on a restricted adapter (128 MiB storage binding, 8 storage
        /// buffers/stage, 16 KB workgroup memory, no f16, no subgroups, no int8 dot).
        #[test]
        fn small_adapter_limits_compile_decoder_and_cohere_shaders() {
            let requested = std::env::var("WGPU_BACKEND").ok().filter(|v| !v.is_empty());
            let backends = requested
                .as_deref()
                .map(wgpu::Backends::from_comma_list)
                .unwrap_or(wgpu::Backends::VULKAN | wgpu::Backends::DX12)
                & wgpu::Instance::enabled_backend_features();
            if backends.is_empty() {
                return;
            }
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = backends;
            let instance = wgpu::Instance::new(desc);
            let Ok(adapter) = pollster::block_on(instance.request_adapter(
                &wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                },
            )) else {
                return;
            };
            if super::check_adapter_info(&adapter.get_info()).is_err() {
                return;
            }
            let limits = wgpu::Limits {
                max_storage_buffer_binding_size: 128 << 20,
                max_storage_buffers_per_shader_stage: 8,
                max_compute_workgroup_storage_size: 16_384,
                ..wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits())
            };
            let (device, _queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("trit-small-limits"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    trace: wgpu::Trace::Off,
                }))
                .expect("small-limit device");

            let dec_attn = include_str!("shaders/cohere_v2/dec_attn.wgsl");
            let dec_self = (dec_attn.to_string()
                + include_str!("shaders/cohere_v2/dec_self_attn.wgsl"))
            .replace("p.hd", "128u");
            let dec_cross = (dec_attn.to_string()
                + include_str!("shaders/cohere_v2/dec_cross_attn.wgsl"))
            .replace("p.hd", "128u");
            let rope = include_str!("shaders/cohere_v2/qk_norm_rope.wgsl").replace("p.hd", "128u");
            let flash = include_str!("shaders/cohere_v2/flash_attn.wgsl").replace("p.hd", "128u");
            let ckv =
                include_str!("shaders/cohere_v2/cross_kv_knorm.wgsl").replace("p.hd", "128u");

            let shaders: &[(&str, &str, &str)] = &[
                (
                    "rrrwr",
                    include_str!("shaders/decoder/gemv_int8.wgsl"),
                    "gemv",
                ),
                (
                    "rrrwr",
                    include_str!("shaders/decoder/gemv_int8_batch.wgsl"),
                    "gemv_batch",
                ),
                (
                    "rwr",
                    include_str!("shaders/decoder/store_kv.wgsl"),
                    "store_kv",
                ),
                (
                    "rrrw",
                    include_str!("shaders/decoder/self_attention.wgsl"),
                    "self_attention",
                ),
                (
                    "rrrwr",
                    include_str!("shaders/decoder/cross_attention_batch.wgsl"),
                    "cross_attention_batch",
                ),
                (
                    "rw",
                    include_str!("shaders/decoder/pack_f16.wgsl"),
                    "pack_f16",
                ),
                (
                    "rrw",
                    include_str!("shaders/decoder/top_tokens.wgsl"),
                    "top_tokens",
                ),
                ("wrrrr", &rope, "qk_norm_rope"),
                ("rrw", &flash, "flash_attn"),
                (
                    "rrw",
                    include_str!("shaders/cohere_v2/glu_mask.wgsl"),
                    "glu_mask",
                ),
                (
                    "rrrrrw",
                    include_str!("shaders/cohere_v2/dwconv1d_bn_silu.wgsl"),
                    "dwconv1d_bn_silu",
                ),
                ("rrrw", &ckv, "cross_kv_knorm"),
                (
                    "rrrwr",
                    include_str!("shaders/cohere_v2/dec_embed_init.wgsl"),
                    "dec_embed_init",
                ),
                (
                    "rrrrrwr",
                    include_str!("shaders/cohere_v2/dec_gemv.wgsl"),
                    "dec_gemv",
                ),
                (
                    "rrrrrwr",
                    include_str!("shaders/cohere_v2/dec_gemv_batch.wgsl"),
                    "dec_gemv_batch",
                ),
                ("rrrrwwwr", &dec_self, "dec_self_attn"),
                ("rrrwr", &dec_cross, "dec_cross_attn"),
                (
                    "rrwwrrw",
                    include_str!("shaders/cohere_v2/dec_next.wgsl"),
                    "dec_next",
                ),
            ];
            for &(access, src, entry) in shaders {
                assert!(
                    access.len() <= 8,
                    "{entry} uses {} storage buffers (> 8)",
                    access.len()
                );
                let layout = super::ops::layout(&device, access, entry);
                super::pipeline(&device, &layout, src, entry, entry)
                    .unwrap_or_else(|e| panic!("small-limit compile failed for {entry}: {e}"));
            }
        }

        /// Verifies bundled SM 6.4 DXIL matches wgpu's WGSL compilation path on
        /// the same DX12 device (catches register-map or `hlsl::Options` drift
        /// after a `wgpu` or `naga` update).
        #[cfg(all(windows, not(feature = "dxil-gen")))]
        #[test]
        fn precompiled_dxil_matches_wgsl_path() {
            let _guard = super::test_lock();
            let Some(gpu) = test_gpu(false) else { return };
            if gpu.dx12_caps().is_none_or(|c| !c.sm64) {
                return;
            }
            let src = include_str!("shaders/encoder/layer_norm.wgsl");
            let expanded = super::shader_source(src);
            assert!(
                super::dxil::lookup(&expanded, "layer_norm").is_some(),
                "layer_norm missing from dxil.pack.z"
            );
            let layout = super::ops::layout(gpu.device(), "rrrw", "dxil-parity");
            let dxil_pipe = super::pipeline_many(
                gpu,
                &[(&layout, src, "layer_norm", "dxil-parity")],
            )
            .expect("dxil layer_norm")
            .into_iter()
            .next()
            .unwrap();
            let wgsl_pipe = super::pipeline(
                gpu.device(),
                &layout,
                src,
                "layer_norm",
                "wgsl-parity",
            )
            .expect("wgsl layer_norm");

            let (rows, d) = (4usize, 128usize);
            let x: Vec<f32> = (0..rows * d).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
            let w: Vec<f32> = (0..d).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect();
            let b: Vec<f32> = (0..d).map(|i| (i % 7) as f32 * 0.05 - 0.15).collect();
            let x_buf = gpu.upload("dxil-x", bytemuck::cast_slice(&x)).unwrap();
            let w_buf = gpu.upload("dxil-w", bytemuck::cast_slice(&w)).unwrap();
            let b_buf = gpu.upload("dxil-b", bytemuck::cast_slice(&b)).unwrap();
            let y_buf = super::ops::storage(gpu.device(), "dxil-y", 4 * rows * d).unwrap();
            let mut params = super::ops::Params::new(gpu, 1).unwrap();
            params.set(0, [rows as u32, d as u32, 1e-5f32.to_bits(), 0]);
            params.write(gpu.queue());
            let bg = super::ops::bind(gpu, &layout, [&x_buf, &w_buf, &b_buf, &y_buf], (&params.buffer, 0));
            let run = |pipe: &wgpu::ComputePipeline| {
                let bytes = (4 * rows * d) as u64;
                let stage = super::ops::readback(gpu.device(), bytes);
                let mut enc = gpu.device().create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(rows as u32, 1, 1);
                }
                enc.copy_buffer_to_buffer(&y_buf, 0, &stage, 0, bytes);
                gpu.flush_uploads();
                gpu.queue().submit([enc.finish()]);
                super::read_buf(&stage, bytes, rows * d).unwrap()
            };
            let got_dxil = run(&dxil_pipe);
            let got_wgsl = run(&wgsl_pipe);
            let diff = got_dxil
                .iter()
                .zip(got_wgsl.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "DXIL vs WGSL layer_norm max diff {diff}");
        }
    }
}
