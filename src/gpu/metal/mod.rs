//! Native Apple Silicon Metal compute engine (`objc2-metal`).
//!
//! Bypasses `wgpu`/Naga on macOS/iOS Apple Silicon (`Apple7+`, M1 through M5) so
//! Trit can run hand-written Metal Shading Language kernels directly:
//! - Metal 4.0 `mpp::tensor_ops::matmul2d` on macOS 26+ (including M5 matrix /
//!   neural accelerators), with automatic fallback to Metal 3.1+
//!   `simdgroup_half8x8` hardware MMA on macOS 13-15 (or `TRIT_METAL_GEMM=m3`).
//! - Fused bias, SiLU, ReLU, exact GELU, paired SwiGLU/GLU, and scaled residual
//!   add epilogues while accumulators stay in registers.
//! - Unified-memory `MTLResourceStorageModeShared` buffers with accurate
//!   resident weight-byte accounting freed on `Drop`.
//! - Native GGML `Q4_0`/`Q8_0` and on-GPU 4-bit affine / 8-bit row decoder GEMV
//!   kernels with optional fused RMSNorm and GPU `DecState::done` gating.
//!
//! Set `TRIT_METAL_NATIVE=0` to disable native Metal (causes `Device::Gpu` to
//! fail and `Device::Auto` to stay on the CPU, since `wgpu` is not linked on Apple targets).
//! Set `TRIT_GPU_PROFILE=1` to log GPU command-buffer times via `crate::log`.

use crate::cpu::buf::Buf;
use crate::cpu::store::{mapping_of, Mapping};
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSObjectProtocol, NSProcessInfo, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLGPUFamily,
    MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceOptions, MTLSize,
};
use parking_lot::{Condvar, Mutex};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

pub(crate) mod audio_encoder;
pub(crate) mod cohere_v2;
pub(crate) mod fastconformer;

/// A library that starts with `prelude.metal`.
macro_rules! with_prelude {
    ($file:literal) => {
        concat!(include_str!("shaders/prelude.metal"), include_str!($file))
    };
}
pub(crate) const COMMON_METAL: &str = with_prelude!("shaders/common.metal");
pub(crate) const COHERE_V2_METAL: &str = include_str!("shaders/cohere_v2.metal");
pub(crate) const GEMM_M4_METAL: &str = with_prelude!("shaders/gemm_m4.metal");
pub(crate) const ENCODERS_METAL: &str = with_prelude!("shaders/encoders.metal");

/// Shared epilogue constants matching `EPI_*` in `prelude.metal`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Epi {
    Store = 0,
    SwiGlu = 1,
    Glu = 2,
    Silu = 3,
    Residual = 4,
    Float = 5,
    ReluFloat = 6,
    GeluExactFloat = 7,
    GeluExactHalf = 8,
    Argmax = 9,
}

impl Epi {
    pub(crate) const fn paired(self) -> bool {
        matches!(self, Self::SwiGlu | Self::Glu)
    }
}

/// Decoder quantization format for `gemv_*` kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GemvFormat {
    /// On-GPU quantized 4-bit affine group-32 (`half2(scale, offset)`).
    Q4Affine,
    /// Native GGML `Q4_0` group-32 (`w = (q - 8) * half_scale`).
    Q4_0,
    /// Native GGML `Q8_0` group-32 (`w = q * half_scale`).
    Q8_0,
    /// Symmetric per-row `int8` (`f32` scale per row).
    Q8Row,
}

impl GemvFormat {
    pub(crate) const fn is_4bit(self) -> bool {
        matches!(self, Self::Q4Affine | Self::Q4_0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GemmParams {
    pub(crate) m: i32,
    pub(crate) n: i32,
    pub(crate) k: i32,
    pub(crate) valid_rows: i32,
    pub(crate) scale: f32,
    pub(crate) pad: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GemvParams {
    pub(crate) n: i32,
    pub(crate) k: i32,
    pub(crate) m: i32,
    pub(crate) scale: f32,
    pub(crate) eps: f32,
    pub(crate) pad: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DecState {
    pub(crate) pos: i32,
    pub(crate) done: i32,
    pub(crate) prompt_len: i32,
    pub(crate) max_len: i32,
    pub(crate) eos: i32,
    pub(crate) pad: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct NormParams {
    pub(crate) d: i32,
    pub(crate) eps: f32,
}

/// Thread-safe handle wrapper for Metal objects documented as thread-safe by Apple
/// (`MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, `MTLComputePipelineState`, `MTLBuffer`).
pub(crate) struct SendObj<T: ?Sized>(Retained<T>);

// SAFETY: Metal devices, queues, libraries, compute pipelines, and buffer handles
// are safe to share across threads; access to `MTLBuffer::contents` is externally
// synchronized by command-buffer completion and caller mutexes.
unsafe impl<T: ?Sized> Send for SendObj<T> {}
// SAFETY: Same Metal thread-safety guarantee as `Send`.
unsafe impl<T: ?Sized> Sync for SendObj<T> {}

impl<T: ?Sized> Deref for SendObj<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: objc2::Message> Clone for SendObj<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

pub(crate) type Pipe = SendObj<ProtocolObject<dyn MTLComputePipelineState>>;
pub(crate) type RawBuf = SendObj<ProtocolObject<dyn MTLBuffer>>;

const WAIT_LIMIT: Duration = Duration::from_secs(10);
const TIMED_OUT_ERR: &str = "native Metal disabled after a prior command timeout";

static WEIGHT_BYTES: AtomicU64 = AtomicU64::new(0);
static METAL_GPU: OnceLock<Result<MetalGpu, String>> = OnceLock::new();
static TIMED_OUT: AtomicBool = AtomicBool::new(false);
static LOGGED_M4_FALLBACK: AtomicBool = AtomicBool::new(false);

/// Total resident bytes across native Metal weight buffers currently alive.
pub(crate) fn weight_bytes() -> u64 {
    WEIGHT_BYTES.load(Ordering::Relaxed)
}

/// Whether native Metal kernels are enabled (`TRIT_METAL_NATIVE != "0"`).
pub(crate) fn enabled() -> bool {
    std::env::var("TRIT_METAL_NATIVE").as_deref() != Ok("0")
}

/// Whether `TRIT_GPU_PROFILE=1` is active.
pub(crate) fn profile_enabled() -> bool {
    std::env::var("TRIT_GPU_PROFILE").as_deref() == Ok("1")
}

/// Brings the weights back to a GPU that rested longer than `READY_FOR`.
pub(crate) fn keep_ready_if_init() {
    if let Some(Ok(m)) = METAL_GPU.get() {
        m.keep_ready();
    }
}

/// Clears standalone Metal scratch buffers if Metal was already initialized.
/// Does not create a Metal device or compile shaders on CPU-only runs.
pub(crate) fn trim_if_init() {
    if let Some(Ok(m)) = METAL_GPU.get() {
        m.trim();
    }
}

/// RAII guard for an `MTLComputeCommandEncoder` that guarantees `endEncoding()`
/// runs even on early `?` returns before commit.
pub(crate) struct ComputeEnc(Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>);

impl fmt::Debug for ComputeEnc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputeEnc")
            .field("active", &self.0.is_some())
            .finish()
    }
}

impl Deref for ComputeEnc {
    type Target = ProtocolObject<dyn MTLComputeCommandEncoder>;

    fn deref(&self) -> &Self::Target {
        self.0.as_deref().expect("ComputeEnc accessed after finish")
    }
}

impl ComputeEnc {
    /// Ends command encoding explicitly before committing the command buffer.
    pub(crate) fn finish(mut self) {
        if let Some(enc) = self.0.take() {
            enc.endEncoding();
        }
    }
}

impl Drop for ComputeEnc {
    fn drop(&mut self) {
        if let Some(enc) = self.0.take() {
            enc.endEncoding();
        }
    }
}

/// Committed Metal command buffer paired with its completion signal for bounded waits.
pub(crate) struct PendingCb {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    state: Arc<(Mutex<bool>, Condvar)>,
}

impl fmt::Debug for PendingCb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingCb")
            .field("status", &self.cb.status())
            .finish()
    }
}

impl PendingCb {
    /// Waits up to 10 seconds for the committed command buffer to finish and returns
    /// GPU execution time in seconds, disabling native Metal if the wait times out.
    pub(crate) fn wait(self) -> Result<f64, String> {
        let deadline = Instant::now() + WAIT_LIMIT;
        let mut done = self.state.0.lock();
        while !*done {
            if self.state.1.wait_until(&mut done, deadline).timed_out() {
                break;
            }
        }
        let finished = *done
            || matches!(
                self.cb.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            );
        drop(done);
        if !finished {
            TIMED_OUT.store(true, Ordering::Release);
            return Err("Metal command timed out after 10 s".into());
        }
        if let Some(err) = self.cb.error() {
            return Err(format!(
                "Metal command failed: {}",
                err.localizedDescription()
            ));
        }
        let start = self.cb.GPUStartTime();
        let end = self.cb.GPUEndTime();
        Ok(if end >= start { end - start } else { 0.0 })
    }
}

/// Bytes the GPU reads or writes: an `MTLBuffer` of its own (shared unified memory
/// or GPU-private), or weights in the mapped cache file. macOS charges a program for
/// the first kind, and not for the second, whose pages it can drop and read again.
pub(crate) struct MetalBuf {
    raw: RawBuf,
    /// Where the bytes start in `raw`, which covers all of a mapped file.
    base: usize,
    len: usize,
    tracked_weight: u64,
    /// The host can read and write the bytes through `ptr`.
    shared: bool,
    file: Option<Arc<MappedFile>>,
}

/// A cache file that Metal reads weights from.
struct MappedFile {
    raw: RawBuf,
    /// After `raw`, so that the file stays mapped until the buffer is gone.
    map: Arc<Mapping>,
    /// How often `touch` had it.
    touches: AtomicU64,
}

/// macOS takes its memory away from a GPU that has no work for a second, and the next
/// call waits until it is back: 0.2 s for Parakeet v3, 0.5 s for Cohere 2B. So a small
/// call uses the weights this often,
const TOUCH_EVERY: Duration = Duration::from_millis(800);
/// for this long after the last real one, as ggml does.
const READY_FOR: Duration = Duration::from_secs(180);

impl fmt::Debug for MetalBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBuf")
            .field("len", &self.len)
            .field("tracked_weight", &self.tracked_weight)
            .field("shared", &self.shared)
            .field("mapped", &self.file.is_some())
            .finish()
    }
}

impl Drop for MetalBuf {
    fn drop(&mut self) {
        if self.tracked_weight > 0 {
            WEIGHT_BYTES.fetch_sub(self.tracked_weight, Ordering::Relaxed);
        }
    }
}

impl MetalBuf {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        self.file.is_some()
    }

    pub(crate) fn ptr(&self) -> *mut u8 {
        assert!(
            self.shared,
            "cannot read/write host pointer on private or mapped MetalBuf"
        );
        self.raw.contents().as_ptr().cast::<u8>()
    }

    /// Exclusive mutable slice over the shared buffer contents.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive host access while no GPU command
        // references this buffer, `StorageModeShared` keeps contents host-visible,
        // and `alloc_shared` / `dummy` ensure `self.len >= 16` with valid non-null `ptr()`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.len) }
    }

    /// Copies `src` bytes into `self` at byte offset `offset`.
    pub(crate) fn write_bytes(&mut self, offset: usize, src: &[u8]) {
        assert!(
            offset.checked_add(src.len()).is_some_and(|e| e <= self.len),
            "MetalBuf write out of bounds: {offset} + {} > {}",
            src.len(),
            self.len
        );
        if src.is_empty() {
            return;
        }
        self.as_mut_slice()[offset..offset + src.len()].copy_from_slice(src);
    }

    /// Copies typed `Pod` slice `src` at byte offset `offset`.
    pub(crate) fn write_pod<T: bytemuck::Pod>(&mut self, offset: usize, src: &[T]) {
        self.write_bytes(offset, bytemuck::cast_slice(src));
    }

    /// Reads `dst.len()` bytes starting at `offset`.
    pub(crate) fn read_bytes(&self, offset: usize, dst: &mut [u8]) {
        assert!(
            offset.checked_add(dst.len()).is_some_and(|e| e <= self.len),
            "MetalBuf read out of bounds: {offset} + {} > {}",
            dst.len(),
            self.len
        );
        if dst.is_empty() {
            return;
        }
        // SAFETY: `offset + dst.len() <= self.len`, buffer is `StorageModeShared`,
        // and caller waited for prior GPU commands writing this range to complete.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr().add(offset), dst.as_mut_ptr(), dst.len());
        }
    }

    /// Reads typed `Pod` values from byte offset `offset` into `dst`.
    pub(crate) fn read_pod<T: bytemuck::Pod>(&self, offset: usize, dst: &mut [T]) {
        self.read_bytes(offset, bytemuck::cast_slice_mut(dst));
    }

    /// Atomic `Acquire` read of one `i32` at byte offset `offset` (for polling `DecState::done`).
    pub(crate) fn read_i32_atomic(&self, offset: usize) -> i32 {
        assert!(
            offset.is_multiple_of(4) && offset.checked_add(4).is_some_and(|e| e <= self.len),
            "MetalBuf i32 read out of bounds/unaligned: {offset} / {}",
            self.len
        );
        let base = self.ptr();
        assert!(
            (base as usize).is_multiple_of(4),
            "MetalBuf base pointer unaligned for i32 atomic read"
        );
        // SAFETY: `base + offset` is 4-byte aligned, in bounds of the shared buffer
        // (`offset + 4 <= self.len`), and valid for atomic `i32` loads across unified memory.
        unsafe { AtomicI32::from_ptr(base.add(offset).cast::<i32>()).load(Ordering::Acquire) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ShaderLib {
    Common,
    CohereV2,
    Metal4,
    Encoders,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PipeKey {
    lib: ShaderLib,
    name: &'static str,
    ints: Vec<(usize, i32)>,
    bools: Vec<(usize, bool)>,
}

/// Reusable scratch buffers for standalone `Layer` calls.
#[derive(Default)]
struct StandaloneScratch {
    x_f32: Option<MetalBuf>,
    x_f16: Option<MetalBuf>,
    xq_f16: Option<MetalBuf>,
    mid_f16: Option<MetalBuf>,
    y_f32: Option<MetalBuf>,
}

impl StandaloneScratch {
    fn ensure<'a>(
        slot: &'a mut Option<MetalBuf>,
        gpu: &MetalGpu,
        bytes: usize,
    ) -> Result<&'a mut MetalBuf, String> {
        let need = bytes.max(16);
        if slot.as_ref().is_none_or(|b| b.len() < need) {
            *slot = Some(gpu.alloc_shared(need, false)?);
        }
        Ok(slot.as_mut().expect("buffer just allocated"))
    }
}

/// Process-wide Apple Silicon Metal device, queue, compiled shader libraries,
/// and cached specialized compute pipelines.
pub(crate) struct MetalGpu {
    device: SendObj<ProtocolObject<dyn MTLDevice>>,
    queue: SendObj<ProtocolObject<dyn MTLCommandQueue>>,
    common_lib: SendObj<ProtocolObject<dyn MTLLibrary>>,
    cohere_lib: OnceLock<Result<SendObj<ProtocolObject<dyn MTLLibrary>>, String>>,
    encoders_lib: SendObj<ProtocolObject<dyn MTLLibrary>>,
    m4_lib: Option<SendObj<ProtocolObject<dyn MTLLibrary>>>,
    dummy: MetalBuf,
    device_name: String,
    label: String,
    path: String,
    max_buffer_len: usize,
    pipelines: Mutex<HashMap<PipeKey, Pipe>>,
    scratch: Mutex<StandaloneScratch>,
    files: Mutex<Vec<Weak<MappedFile>>>,
    /// When a call last used the GPU.
    used: Mutex<Instant>,
    /// The thread of `touch_files`.
    toucher: OnceLock<Option<std::thread::Thread>>,
}

impl fmt::Debug for MetalGpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalGpu")
            .field("device_name", &self.device_name)
            .field("label", &self.label)
            .field("metal4", &self.m4_lib.is_some())
            .field("max_buffer_len", &self.max_buffer_len)
            .finish()
    }
}

impl MetalGpu {
    /// Returns the shared native Metal runtime on Apple Silicon (`Apple7+`).
    pub(crate) fn get() -> Result<&'static Self, String> {
        if TIMED_OUT.load(Ordering::Acquire) {
            return Err(TIMED_OUT_ERR.into());
        }
        if !enabled() {
            return Err("native Metal disabled by TRIT_METAL_NATIVE=0".into());
        }
        METAL_GPU
            .get_or_init(Self::init)
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Returns an error if a prior Metal command timed out and disabled native Metal.
    #[allow(clippy::unused_self)]
    pub(crate) fn check_alive(&self) -> Result<(), String> {
        if TIMED_OUT.load(Ordering::Acquire) {
            return Err(TIMED_OUT_ERR.into());
        }
        Ok(())
    }

    pub(crate) fn has_metal4(&self) -> bool {
        self.m4_lib.is_some()
    }

    pub(crate) fn dummy(&self) -> &MetalBuf {
        &self.dummy
    }

    pub(crate) fn path(&self) -> &str {
        &self.path
    }

    fn init() -> Result<Self, String> {
        let start = Instant::now();
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| "no Metal system device".to_string())?;
        let device_name = device.name().to_string();
        let max_buffer_len = device.maxBufferLength();
        let native_apple7 = device.supportsFamily(MTLGPUFamily::Apple7);
        let apple_silicon = native_apple7
            || (cfg!(target_arch = "aarch64")
                && device.supportsFamily(MTLGPUFamily::Apple5)
                && device_name.contains("Paravirtual"));
        if !apple_silicon {
            return Err(format!(
                "Metal device `{device_name}` is not Apple Silicon (requires Apple7+)"
            ));
        }
        if !device.hasUnifiedMemory() {
            return Err(format!(
                "Metal device `{device_name}` does not expose unified memory"
            ));
        }
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| "failed to create Metal command queue".to_string())?;

        let common_opts = compile_options(None);
        let common_src = NSString::from_str(COMMON_METAL);
        let common_lib = device
            .newLibraryWithSource_options_error(&common_src, Some(&common_opts))
            .map_err(|e| {
                format!(
                    "failed to compile Metal 3 shaders: {}",
                    e.localizedDescription()
                )
            })?;

        let probe_ints = [(0usize, Epi::Store as i32)];
        let probe_bools = [(1usize, false), (5usize, false)];
        let mut pipelines = HashMap::new();
        let m3_probe = compile_pipeline(
            &device,
            &common_lib,
            "gemm_m3_32x32_4",
            &probe_ints,
            &probe_bools,
        )?;
        pipelines.insert(
            PipeKey {
                lib: ShaderLib::Common,
                name: "gemm_m3_32x32_4",
                ints: probe_ints.to_vec(),
                bools: probe_bools.to_vec(),
            },
            m3_probe,
        );

        let os_major = NSProcessInfo::processInfo()
            .operatingSystemVersion()
            .majorVersion;
        let encoders_ver = if (cfg!(any(target_os = "ios", target_os = "tvos")) && os_major >= 17)
            || (!cfg!(any(target_os = "ios", target_os = "tvos")) && os_major >= 14)
        {
            Some(MTLLanguageVersion::Version3_1)
        } else {
            None
        };
        let enc_opts = compile_options(encoders_ver);
        let enc_src = NSString::from_str(ENCODERS_METAL);
        let encoders_lib = device
            .newLibraryWithSource_options_error(&enc_src, Some(&enc_opts))
            .map_err(|e| {
                format!(
                    "failed to compile Metal encoder shaders: {}",
                    e.localizedDescription()
                )
            })?;

        let force_m3 = std::env::var("TRIT_METAL_GEMM").as_deref() == Ok("m3");
        let paired_ints = [(0usize, Epi::SwiGlu as i32)];
        let m4_lib = if native_apple7 && !force_m3 && os_major >= 26 {
            let m4_opts = compile_options(Some(MTLLanguageVersion::Version4_0));
            let m4_src = NSString::from_str(GEMM_M4_METAL);
            match device.newLibraryWithSource_options_error(&m4_src, Some(&m4_opts)) {
                Ok(lib) => {
                    let probe = compile_pipeline(
                        &device,
                        &lib,
                        "gemm_m4_32x32_4",
                        &probe_ints,
                        &probe_bools,
                    )
                    .and_then(|unpaired| {
                        let paired = compile_pipeline(
                            &device,
                            &lib,
                            "gemm_m4_32x64_2",
                            &paired_ints,
                            &probe_bools,
                        )?;
                        Ok((unpaired, paired))
                    });
                    match probe {
                        Ok((unpaired, paired)) => {
                            pipelines.insert(
                                PipeKey {
                                    lib: ShaderLib::Metal4,
                                    name: "gemm_m4_32x32_4",
                                    ints: probe_ints.to_vec(),
                                    bools: probe_bools.to_vec(),
                                },
                                unpaired,
                            );
                            pipelines.insert(
                                PipeKey {
                                    lib: ShaderLib::Metal4,
                                    name: "gemm_m4_32x64_2",
                                    ints: paired_ints.to_vec(),
                                    bools: probe_bools.to_vec(),
                                },
                                paired,
                            );
                            Some(SendObj(lib))
                        }
                        Err(err) => {
                            crate::log(&format!(
                                "Metal 4 tensor ops unavailable ({err}); using Metal 3 simdgroup_matrix"
                            ));
                            None
                        }
                    }
                }
                Err(err) => {
                    crate::log(&format!(
                        "Metal 4 tensor ops unavailable ({}); using Metal 3 simdgroup_matrix",
                        err.localizedDescription()
                    ));
                    None
                }
            }
        } else {
            None
        };

        let raw_dummy = device
            .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| "failed to allocate Metal dummy buffer".to_string())?;
        let dummy = MetalBuf {
            raw: SendObj(raw_dummy),
            base: 0,
            len: 64,
            tracked_weight: 0,
            shared: true,
            file: None,
        };
        let mode = if m4_lib.is_some() {
            "Metal 4 tensor ops"
        } else {
            "Metal 3 simdgroup_matrix"
        };
        let label = format!("native {mode}");
        let path = format!("{device_name}, Metal, f16 ({label})");
        if profile_enabled() {
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            crate::log(&format!("metal device and shaders {ms:.1}ms"));
        }

        Ok(Self {
            device: SendObj(device),
            queue: SendObj(queue),
            common_lib: SendObj(common_lib),
            cohere_lib: OnceLock::new(),
            encoders_lib: SendObj(encoders_lib),
            m4_lib,
            dummy,
            device_name,
            label,
            path,
            max_buffer_len,
            pipelines: Mutex::new(pipelines),
            scratch: Mutex::new(StandaloneScratch::default()),
            files: Mutex::default(),
            used: Mutex::new(Instant::now()),
            toucher: OnceLock::new(),
        })
    }

    fn alloc_with_options(
        &self,
        bytes: usize,
        options: MTLResourceOptions,
        shared: bool,
        is_weight: bool,
    ) -> Result<MetalBuf, String> {
        let alloc_len = bytes.max(16);
        if alloc_len > self.max_buffer_len {
            return Err(format!(
                "Metal allocation {alloc_len} bytes exceeds maxBufferLength ({})",
                self.max_buffer_len
            ));
        }
        let raw = self
            .device
            .newBufferWithLength_options(alloc_len, options)
            .ok_or_else(|| format!("Metal failed to allocate {alloc_len} bytes"))?;
        let tracked = if is_weight { alloc_len as u64 } else { 0 };
        if tracked > 0 {
            WEIGHT_BYTES.fetch_add(tracked, Ordering::Relaxed);
        }
        Ok(MetalBuf {
            raw: SendObj(raw),
            base: 0,
            len: alloc_len,
            tracked_weight: tracked,
            shared,
            file: None,
        })
    }

    /// Weights where they are, when they lie in the mapped cache file.
    fn mapped(&self, bytes: &[u8]) -> Option<MetalBuf> {
        let (map, base) = mapping_of(bytes)?;
        let file = self.file(map)?;
        WEIGHT_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Some(MetalBuf {
            raw: file.raw.clone(),
            base,
            len: bytes.len(),
            tracked_weight: bytes.len() as u64,
            shared: false,
            file: Some(file),
        })
    }

    /// The buffer over all of `map`. `None` when the file is longer than a buffer can be.
    fn file(&self, map: Arc<Mapping>) -> Option<Arc<MappedFile>> {
        let mut files = self.files.lock();
        files.retain(|file| file.strong_count() > 0);
        let mut known = files.iter().filter_map(Weak::upgrade);
        if let Some(file) = known.find(|file| Arc::ptr_eq(&file.map, &map)) {
            return Some(file);
        }
        let (pages, len) = map.pages();
        if len > self.max_buffer_len {
            return None;
        }
        let pages = NonNull::new(pages.cast_mut())?.cast::<c_void>();
        // SAFETY: these are whole pages of `map`, which outlives the buffer
        // (`MappedFile`), and no kernel writes to weights.
        let raw = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pages,
                    len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }?;
        let raw = SendObj(raw);
        let file = Arc::new(MappedFile {
            raw,
            map,
            touches: AtomicU64::new(0),
        });
        files.push(Arc::downgrade(&file));
        drop(files);
        self.keep_ready();
        Some(file)
    }

    /// Brings the weights of the files to the GPU, and keeps them there for `READY_FOR`.
    pub(crate) fn keep_ready(&self) {
        *self.used.lock() = Instant::now();
        let toucher = self.toucher.get_or_init(|| {
            let thread = std::thread::Builder::new().name("trit-metal".into());
            let run = || Self::get().map_or((), Self::touch_files);
            // Without the thread, a call after a pause waits.
            thread.spawn(run).ok().map(|thread| thread.thread().clone())
        });
        if let Some(thread) = toucher {
            thread.unpark();
        }
    }

    fn touch_files(&self) {
        let mut last = Instant::now();
        while self.check_alive().is_ok() {
            let files: Vec<_> = {
                let files = self.files.lock();
                files.iter().filter_map(Weak::upgrade).collect()
            };
            let used = *self.used.lock();
            if files.is_empty() || used.elapsed() > READY_FOR {
                drop(files);
                std::thread::park();
                continue;
            }
            // A new file at once: the load goes on, but the first call would wait.
            let new = files
                .iter()
                .any(|file| file.touches.load(Ordering::Relaxed) == 0);
            let rest = TOUCH_EVERY.saturating_sub(last.max(used).elapsed());
            if new || rest.is_zero() {
                for file in &files {
                    file.touches.fetch_add(1, Ordering::Relaxed);
                }
                self.touch(&files);
                last = Instant::now();
            } else {
                drop(files);
                std::thread::park_timeout(rest);
            }
        }
    }

    /// One thread of a kernel reads each file: all of a buffer must be there for a
    /// command that uses it. This is no call of the program: it does not count as a use
    /// (`command_buffer`), and neither an error nor a long wait turns Metal off
    /// (`PendingCb::wait`).
    fn touch(&self, files: &[Arc<MappedFile>]) -> Option<()> {
        let pipe = self.pipeline("f32_to_f16", &[], &[]).ok()?;
        let out = self.alloc_shared(16, false).ok()?;
        let cb = self.queue.commandBuffer()?;
        let enc = Self::compute_encoder(&cb).ok()?;
        enc.setComputePipelineState(&pipe);
        set_buf(&enc, &out, 0, 1);
        set_bytes(&enc, &1u32, 2);
        for file in files {
            // SAFETY: the file and its buffer live until the command is done.
            unsafe { enc.setBuffer_offset_atIndex(Some(&file.raw), 0, 0) };
            dispatch_tg(&enc, (1, 1, 1), (1, 1, 1));
        }
        enc.finish();
        cb.commit();
        cb.waitUntilCompleted();
        Some(())
    }

    pub(crate) fn alloc_shared(&self, bytes: usize, is_weight: bool) -> Result<MetalBuf, String> {
        self.alloc_with_options(
            bytes,
            MTLResourceOptions::StorageModeShared,
            true,
            is_weight,
        )
    }

    pub(crate) fn alloc_private(&self, bytes: usize, is_weight: bool) -> Result<MetalBuf, String> {
        self.alloc_with_options(
            bytes,
            MTLResourceOptions::StorageModePrivate,
            false,
            is_weight,
        )
    }

    pub(crate) fn upload_pod<T: bytemuck::Pod>(
        &self,
        data: &[T],
        is_weight: bool,
    ) -> Result<MetalBuf, String> {
        let bytes = bytemuck::cast_slice::<T, u8>(data);
        if let Some(buf) = is_weight.then(|| self.mapped(bytes)).flatten() {
            return Ok(buf);
        }
        let mut buf = self.alloc_shared(bytes.len(), is_weight)?;
        buf.write_bytes(0, bytes);
        Ok(buf)
    }

    pub(crate) fn command_buffer(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, String> {
        self.check_alive()?;
        let before = std::mem::replace(&mut *self.used.lock(), Instant::now());
        if before.elapsed() > READY_FOR {
            if let Some(Some(thread)) = self.toucher.get() {
                thread.unpark();
            }
        }
        self.queue
            .commandBuffer()
            .ok_or_else(|| "failed to create Metal command buffer".to_string())
    }

    pub(crate) fn compute_encoder(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<ComputeEnc, String> {
        cb.computeCommandEncoder()
            .map(|enc| ComputeEnc(Some(enc)))
            .ok_or_else(|| "failed to create Metal compute encoder".to_string())
    }

    pub(crate) fn commit(cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>) -> PendingCb {
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let sig = Arc::clone(&state);
        let block = RcBlock::new(move |_cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            let mut done = sig.0.lock();
            *done = true;
            sig.1.notify_all();
        });
        // SAFETY: `RcBlock::as_ptr(&block)` is a valid non-null Objective-C block matching
        // `MTLCommandBufferHandler`; Metal copies and retains the block via `_Block_copy`
        // before `addCompletedHandler:` returns, and `cb` has not been committed yet.
        unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&block)) };
        cb.commit();
        PendingCb { cb, state }
    }

    pub(crate) fn pipeline(
        &self,
        name: &'static str,
        ints: &[(usize, i32)],
        bools: &[(usize, bool)],
    ) -> Result<Pipe, String> {
        self.pipeline_in(ShaderLib::Common, name, ints, bools)
    }

    pub(crate) fn pipeline_cohere(
        &self,
        name: &'static str,
        ints: &[(usize, i32)],
        bools: &[(usize, bool)],
    ) -> Result<Pipe, String> {
        self.pipeline_in(ShaderLib::CohereV2, name, ints, bools)
    }

    pub(crate) fn pipeline_m4(
        &self,
        name: &'static str,
        ints: &[(usize, i32)],
        bools: &[(usize, bool)],
    ) -> Result<Pipe, String> {
        self.pipeline_in(ShaderLib::Metal4, name, ints, bools)
    }

    pub(crate) fn encoder_pipeline(
        &self,
        name: &'static str,
        ints: &[(usize, i32)],
        bools: &[(usize, bool)],
    ) -> Result<Pipe, String> {
        self.pipeline_in(ShaderLib::Encoders, name, ints, bools)
    }

    fn cohere_library(&self) -> Result<&ProtocolObject<dyn MTLLibrary>, String> {
        self.cohere_lib
            .get_or_init(|| {
                let opts = compile_options(None);
                let src = NSString::from_str(COHERE_V2_METAL);
                self.device
                    .newLibraryWithSource_options_error(&src, Some(&opts))
                    .map(SendObj)
                    .map_err(|e| {
                        format!(
                            "failed to compile Cohere V2 Metal shaders: {}",
                            e.localizedDescription()
                        )
                    })
            })
            .as_deref()
            .map_err(Clone::clone)
    }

    fn pipeline_in(
        &self,
        lib_kind: ShaderLib,
        name: &'static str,
        ints: &[(usize, i32)],
        bools: &[(usize, bool)],
    ) -> Result<Pipe, String> {
        let mut int_key = ints.to_vec();
        int_key.sort_unstable_by_key(|(idx, _)| *idx);
        let mut bool_key = bools.to_vec();
        bool_key.sort_unstable_by_key(|(idx, _)| *idx);
        let key = PipeKey {
            lib: lib_kind,
            name,
            ints: int_key,
            bools: bool_key,
        };
        if let Some(cached) = self.pipelines.lock().get(&key) {
            return Ok(cached.clone());
        }
        let lib: &ProtocolObject<dyn MTLLibrary> = match lib_kind {
            ShaderLib::Common => &self.common_lib,
            ShaderLib::CohereV2 => self.cohere_library()?,
            ShaderLib::Encoders => &self.encoders_lib,
            ShaderLib::Metal4 => self
                .m4_lib
                .as_deref()
                .ok_or_else(|| "Metal 4 library not initialized".to_string())?,
        };
        let start = Instant::now();
        let pipe = compile_pipeline(&self.device, lib, name, &key.ints, &key.bools)?;
        if profile_enabled() {
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            crate::log(&format!("metal pipeline {name} {:?} {ms:.1}ms", key.ints));
        }
        self.pipelines.lock().insert(key, pipe.clone());
        Ok(pipe)
    }

    pub(crate) fn encode_f32_to_f16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src: (&MetalBuf, usize),
        dst: (&MetalBuf, usize),
        elems: usize,
    ) -> Result<(), String> {
        if elems == 0 {
            return Ok(());
        }
        let count =
            u32::try_from(elems).map_err(|_| "Metal f32_to_f16 count overflows u32".to_string())?;
        let pipe = self.pipeline("f32_to_f16", &[], &[])?;
        enc.setComputePipelineState(&pipe);
        set_buf(enc, src.0, src.1, 0);
        set_buf(enc, dst.0, dst.1, 1);
        set_bytes(enc, &count, 2);
        dispatch_tg(enc, (elems.div_ceil(256), 1, 1), (256, 1, 1));
        Ok(())
    }

    pub(crate) fn encode_quantize_g128_f32_to_half(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src: (&MetalBuf, usize),
        dst: (&MetalBuf, usize),
        rows: usize,
        k: usize,
    ) -> Result<(), String> {
        self.encode_quantize_g128_inner(enc, "quantize_group128_f32_to_half", src, dst, rows, k)
    }

    pub(crate) fn encode_quantize_g128_half(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src: (&MetalBuf, usize),
        dst: (&MetalBuf, usize),
        rows: usize,
        k: usize,
    ) -> Result<(), String> {
        self.encode_quantize_g128_inner(enc, "quantize_group128_half", src, dst, rows, k)
    }

    fn encode_quantize_g128_inner(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        kernel: &'static str,
        src: (&MetalBuf, usize),
        dst: (&MetalBuf, usize),
        rows: usize,
        k: usize,
    ) -> Result<(), String> {
        if rows == 0 || k == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(128) {
            return Err(format!(
                "Metal group-128 quantization requires k % 128 == 0, got {k}"
            ));
        }
        let k_u32 = u32::try_from(k).map_err(|_| "Metal quantize k overflows u32".to_string())?;
        let pipe = self.encoder_pipeline(kernel, &[], &[])?;
        enc.setComputePipelineState(&pipe);
        set_buf(enc, src.0, src.1, 0);
        set_buf(enc, dst.0, dst.1, 1);
        set_bytes(enc, &k_u32, 2);
        dispatch_tg(enc, (k / 128, rows, 1), (32, 1, 1));
        Ok(())
    }

    /// Encodes `Y[M, N] = X[M, K] * W[N, K]^T + epilogue` using Metal 4 tensor ops
    /// when available or Metal 3 `simdgroup_half8x8` MMA otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_gemm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: (&MetalBuf, usize),
        w: (&MetalBuf, usize),
        bias: Option<(&MetalBuf, usize)>,
        out: (&MetalBuf, usize),
        params: GemmParams,
        epi: Epi,
        mask_valid: bool,
    ) -> Result<(), String> {
        if params.m <= 0 || params.n <= 0 {
            return Ok(());
        }
        let paired = epi.paired();
        let has_bias = bias.is_some();
        let ints = [(0usize, epi as i32)];
        let bools = [(1usize, has_bias), (5usize, mask_valid)];
        let (pipe, tm, tn, sgs) = if self.m4_lib.is_some() {
            let (tm, tn, sgs, name) = pick_tile_m4(false, params.m, params.n, paired);
            match self.pipeline_m4(name, &ints, &bools) {
                Ok(pipe) => (pipe, tm, tn, sgs),
                Err(err) => {
                    if !LOGGED_M4_FALLBACK.swap(true, Ordering::Relaxed) {
                        crate::log(&format!(
                            "Metal 4 kernel `{name}` failed ({err}); falling back to Metal 3"
                        ));
                    }
                    let (tm3, tn3, sgs3, m3_name) = pick_tile_m3(params.m, params.n, paired);
                    (self.pipeline(m3_name, &ints, &bools)?, tm3, tn3, sgs3)
                }
            }
        } else {
            let (tm, tn, sgs, name) = pick_tile_m3(params.m, params.n, paired);
            (self.pipeline(name, &ints, &bools)?, tm, tn, sgs)
        };
        enc.setComputePipelineState(&pipe);
        set_buf(enc, x.0, x.1, 0);
        set_buf(enc, w.0, w.1, 1);
        match bias {
            Some((b, off)) => set_buf(enc, b, off, 2),
            None => set_buf(enc, &self.dummy, 0, 2),
        }
        set_buf(enc, out.0, out.1, 3);
        set_bytes(enc, &params, 4);
        let gx = (params.n as usize).div_ceil(tn);
        let gy = (params.m as usize).div_ceil(tm);
        dispatch_tg(enc, (gx, gy, 1), (32 * sgs, 1, 1));
        Ok(())
    }

    /// Encodes `gemm_m3_int8` (`i8` weights + per-group `f32` scales).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_gemm_int8(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: (&MetalBuf, usize),
        codes: (&MetalBuf, usize),
        scales: (&MetalBuf, usize),
        layout: Int8Layout,
        bias: Option<(&MetalBuf, usize)>,
        out: (&MetalBuf, usize),
        params: GemmParams,
        epi: Epi,
        mask_valid: bool,
    ) -> Result<(), String> {
        if params.m <= 0 || params.n <= 0 {
            return Ok(());
        }
        let tile = pick_tile_m3_spec(params.m, params.n, epi.paired());
        let ints = [
            (0usize, epi as i32),
            (6usize, layout.group_shift as i32),
            (7usize, layout.run_shift as i32),
        ];
        let bools = [(1usize, bias.is_some()), (5usize, mask_valid)];
        let pipe = self.encoder_pipeline(tile.int8, &ints, &bools)?;
        enc.setComputePipelineState(&pipe);
        set_buf(enc, x.0, x.1, 0);
        set_buf(enc, codes.0, codes.1, 1);
        match bias {
            Some((b, off)) => set_buf(enc, b, off, 2),
            None => set_buf(enc, &self.dummy, 0, 2),
        }
        set_buf(enc, out.0, out.1, 3);
        set_bytes(enc, &params, 4);
        set_buf(enc, scales.0, scales.1, 5);
        let gx = (params.n as usize).div_ceil(tile.tn);
        let gy = (params.m as usize).div_ceil(tile.tm);
        dispatch_tg(enc, (gx, gy, 1), (32 * tile.sgs, 1, 1));
        Ok(())
    }

    /// Encodes `gemm_m3_ternary` directly over already-quantized `half` activations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_gemm_ternary_raw(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_half: (&MetalBuf, usize),
        codes: (&MetalBuf, usize),
        scales: (&MetalBuf, usize),
        bias: Option<(&MetalBuf, usize)>,
        out: (&MetalBuf, usize),
        params: GemmParams,
        epi: Epi,
        mask_valid: bool,
    ) -> Result<(), String> {
        if params.m <= 0 || params.n <= 0 {
            return Ok(());
        }
        let tile = pick_tile_m3_spec(params.m, params.n, epi.paired());
        let ints = [(0usize, epi as i32)];
        let bools = [(1usize, bias.is_some()), (5usize, mask_valid)];
        let pipe = self.encoder_pipeline(tile.ternary, &ints, &bools)?;
        enc.setComputePipelineState(&pipe);
        set_buf(enc, x_half.0, x_half.1, 0);
        set_buf(enc, codes.0, codes.1, 1);
        match bias {
            Some((b, off)) => set_buf(enc, b, off, 2),
            None => set_buf(enc, &self.dummy, 0, 2),
        }
        set_buf(enc, out.0, out.1, 3);
        set_bytes(enc, &params, 4);
        set_buf(enc, scales.0, scales.1, 5);
        let gx = (params.n as usize).div_ceil(tile.tn);
        let gy = (params.m as usize).div_ceil(tile.tm);
        dispatch_tg(enc, (gx, gy, 1), (32 * tile.sgs, 1, 1));
        Ok(())
    }

    /// Dispatches any `LayerWeights` variant, inserting group-128 activation quantization for
    /// `Ternary` weights when `xq_half` is supplied.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_mat(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        weights: &LayerWeights,
        bias: Option<(&MetalBuf, usize)>,
        x_half: (&MetalBuf, usize),
        xq_half: Option<(&MetalBuf, usize)>,
        out: (&MetalBuf, usize),
        params: GemmParams,
        epi: Epi,
        mask_valid: bool,
    ) -> Result<(), String> {
        match weights {
            LayerWeights::F16(w) => {
                self.encode_gemm(enc, x_half, (w, 0), bias, out, params, epi, mask_valid)
            }
            LayerWeights::Int8 {
                codes,
                scales,
                layout,
            } => self.encode_gemm_int8(
                enc,
                x_half,
                (codes, 0),
                (scales, 0),
                *layout,
                bias,
                out,
                params,
                epi,
                mask_valid,
            ),
            LayerWeights::Ternary { codes, scales } => {
                let x_in = if params.m > 0 && params.k > 0 {
                    let q_dst = xq_half.ok_or_else(|| {
                        "Metal ternary matmul requires activation quantization scratch".to_string()
                    })?;
                    self.encode_quantize_g128_half(
                        enc,
                        x_half,
                        q_dst,
                        params.m as usize,
                        params.k as usize,
                    )?;
                    q_dst
                } else {
                    x_half
                };
                self.encode_gemm_ternary_raw(
                    enc,
                    x_in,
                    (codes, 0),
                    (scales, 0),
                    bias,
                    out,
                    params,
                    epi,
                    mask_valid,
                )
            }
        }
    }

    /// Dispatches `layernorm_rows` (`f32 -> half`) or `layernorm_rows_f32` (`f32 -> f32`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_layernorm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_f32: (&MetalBuf, usize),
        w_f32: (&MetalBuf, usize),
        b_f32: Option<(&MetalBuf, usize)>,
        out: (&MetalBuf, usize),
        rows: usize,
        d: usize,
        eps: f32,
        out_f32: bool,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        if d == 0 {
            return Err("Metal layernorm width cannot be zero".into());
        }
        let d_i32 =
            i32::try_from(d).map_err(|_| "Metal layernorm width overflows i32".to_string())?;
        let bools = [(1usize, b_f32.is_some())];
        let pipe = if out_f32 {
            self.encoder_pipeline("layernorm_rows_f32", &[], &bools)?
        } else {
            self.pipeline("layernorm_rows", &[], &bools)?
        };
        enc.setComputePipelineState(&pipe);
        set_buf(enc, x_f32.0, x_f32.1, 0);
        set_buf(enc, w_f32.0, w_f32.1, 1);
        match b_f32 {
            Some((b, off)) => set_buf(enc, b, off, 2),
            None => set_buf(enc, &self.dummy, 0, 2),
        }
        set_buf(enc, out.0, out.1, 3);
        set_bytes(enc, &NormParams { d: d_i32, eps }, 4);
        let tpg = d.clamp(32, 256).next_power_of_two().min(256);
        dispatch_tg(enc, (rows, 1, 1), (tpg, 1, 1));
        Ok(())
    }

    /// Clears standalone scratch buffers when `release_memory()` runs.
    pub(crate) fn trim(&self) {
        let mut s = self.scratch.lock();
        *s = StandaloneScratch::default();
    }
}

/// Moonshine projects the same encoder rows into each decoder layer's keys
/// and values. Keep the original per-layer weights, bias and GEMM shape.
pub(crate) fn cross_kv(
    mats: &[fastconformer::Mat],
    x: &[f32],
    rows: usize,
    d: usize,
) -> Result<Buf, String> {
    let invalid = || "invalid Metal cross-attention dimensions".to_string();
    let n = d.checked_mul(2).ok_or_else(invalid)?;
    let stride = rows.checked_mul(n).ok_or_else(invalid)?;
    let bytes = stride
        .checked_mul(4)
        .and_then(|b| b.checked_mul(mats.len()))
        .ok_or_else(invalid)?;
    if rows == 0
        || d == 0
        || mats.is_empty()
        || x.len() != stride / 2
        || mats
            .iter()
            .any(|m| m.n() != n || m.k() != d || m.is_ternary())
    {
        return Err(invalid());
    }
    let m = i32::try_from(rows).map_err(|_| invalid())?;
    let params = GemmParams {
        m,
        n: i32::try_from(n).map_err(|_| invalid())?,
        k: i32::try_from(d).map_err(|_| invalid())?,
        valid_rows: m,
        scale: 1.0,
        pad: [0; 3],
    };
    let gpu = MetalGpu::get()?;
    let mut scratch = gpu.scratch.lock();
    let StandaloneScratch {
        x_f32,
        x_f16,
        y_f32,
        ..
    } = &mut *scratch;
    let input = StandaloneScratch::ensure(x_f32, gpu, x.len() * 4)?;
    let half = StandaloneScratch::ensure(x_f16, gpu, x.len() * 2)?;
    let output = StandaloneScratch::ensure(y_f32, gpu, bytes)?;
    input.write_pod(0, x);
    let cb = gpu.command_buffer()?;
    let enc = MetalGpu::compute_encoder(&cb)?;
    gpu.encode_f32_to_f16(&enc, (input, 0), (half, 0), x.len())?;
    for (i, mat) in mats.iter().enumerate() {
        gpu.encode_mat(
            &enc,
            mat.weights(),
            mat.bias().map(|b| (b.as_ref(), 0)),
            (half, 0),
            None,
            (output, i * stride * 4),
            params,
            Epi::Float,
            false,
        )?;
    }
    enc.finish();
    let seconds = MetalGpu::commit(cb).wait()?;
    let mut out = Buf::scratch(bytes / 4);
    output.read_pod(0, &mut out);
    drop(scratch);
    if profile_enabled() {
        crate::log(&format!(
            "metal cross_kv rows={rows} layers={} gpu={:.2}ms",
            mats.len(),
            seconds * 1000.0
        ));
    }
    Ok(out)
}

/// How int8 weights and their scales lie in memory.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Int8Layout {
    /// log2 of the inputs that share a scale.
    pub(crate) group_shift: u32,
    /// 0: row after row. 2 or 3: as the CPU's kernels have them, eight rows
    /// at a time, 4 or 8 inputs of each row in turn (`cpu::int8::Path::at`).
    pub(crate) run_shift: u32,
}

#[derive(Clone, Debug)]
pub(crate) enum LayerWeights {
    F16(Arc<MetalBuf>),
    Int8 {
        codes: Arc<MetalBuf>,
        scales: Arc<MetalBuf>,
        layout: Int8Layout,
    },
    Ternary {
        codes: Arc<MetalBuf>,
        scales: Arc<MetalBuf>,
    },
}

/// Native Metal dense layer supporting `f32` (converted to `f16` at load), `f16`,
/// `int8` (group 32 or 128), and `ternary` (BitNet 2-bit group 128).
#[derive(Clone, Debug)]
pub(crate) struct Layer {
    weights: LayerWeights,
    bias: Option<Arc<MetalBuf>>,
    n: usize,
    k: usize,
}

impl Layer {
    fn check_dims(tag: &str, n: usize, k: usize, elems: usize) -> Result<(), String> {
        if n.checked_mul(k) != Some(elems) {
            return Err(format!("Metal {tag} layer {n}x{k} has {elems} weights"));
        }
        let _ = i32::try_from(n).map_err(|_| format!("Metal layer {n} rows overflow i32"))?;
        let _ = i32::try_from(k).map_err(|_| format!("Metal layer {k} cols overflow i32"))?;
        Ok(())
    }

    fn upload_bias(
        gpu: &MetalGpu,
        n: usize,
        bias: Option<&[f32]>,
    ) -> Result<Option<Arc<MetalBuf>>, String> {
        match bias {
            Some(b) => {
                if b.len() != n {
                    return Err(format!("Metal bias has {} values, expected {n}", b.len()));
                }
                Ok(Some(Arc::new(gpu.upload_pod(b, true)?)))
            }
            None => Ok(None),
        }
    }

    pub(crate) fn f32(
        n: usize,
        k: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self, String> {
        Self::check_dims("f32", n, k, weight.len())?;
        let gpu = MetalGpu::get()?;
        let bits: Vec<u16> = weight
            .iter()
            .map(|&w| crate::cpu::tensors::f32_to_f16(w))
            .collect();
        let buf = gpu.upload_pod(&bits, true)?;
        Ok(Self {
            weights: LayerWeights::F16(Arc::new(buf)),
            bias: Self::upload_bias(gpu, n, bias)?,
            n,
            k,
        })
    }

    pub(crate) fn f16_bits(
        n: usize,
        k: usize,
        bits: &[u16],
        bias: Option<&[f32]>,
    ) -> Result<Self, String> {
        Self::check_dims("f16", n, k, bits.len())?;
        let gpu = MetalGpu::get()?;
        let buf = gpu.upload_pod(bits, true)?;
        Ok(Self {
            weights: LayerWeights::F16(Arc::new(buf)),
            bias: Self::upload_bias(gpu, n, bias)?,
            n,
            k,
        })
    }

    pub(crate) fn int8_bytes(
        n: usize,
        k: usize,
        group: usize,
        codes: &[i8],
        scales: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self, String> {
        Self::int8_packed(n, k, group, 0, codes, scales, bias)
    }

    /// `Int8::packed` as it lies in memory: its weights stay in the cache file.
    pub(crate) fn int8_packed(
        n: usize,
        k: usize,
        group: usize,
        run_shift: u32,
        codes: &[i8],
        scales: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self, String> {
        Self::check_dims("int8", n, k, codes.len())?;
        if run_shift != 0 && !n.is_multiple_of(8) {
            return Err(format!("int8 gpu layer {n}x{k} is not in blocks of 8 rows"));
        }
        let codes = bytemuck::cast_slice(codes);
        Self::int8_inner(n, k, group, run_shift, codes, scales, bias)
    }

    pub(crate) fn int8_words(
        n: usize,
        k: usize,
        group: usize,
        words: &[u32],
        scales: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self, String> {
        let _ = i32::try_from(n).map_err(|_| format!("Metal layer {n} rows overflow i32"))?;
        let _ = i32::try_from(k).map_err(|_| format!("Metal layer {k} cols overflow i32"))?;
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
        Self::int8_inner(n, k, group, 0, bytemuck::cast_slice(words), scales, bias)
    }

    fn int8_inner(
        n: usize,
        k: usize,
        group: usize,
        run_shift: u32,
        code_bytes: &[u8],
        scales: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self, String> {
        let group_shift = match group {
            32 => 5u32,
            128 => 7u32,
            _ => return Err(format!("int8 gpu layer unsupported group size {group}")),
        };
        let gpu = MetalGpu::get()?;
        let groups = k / group;
        let expected_scales = n
            .checked_mul(groups)
            .ok_or_else(|| format!("int8 gpu layer {n}x{k} scales overflow"))?;
        if !k.is_multiple_of(32) || !k.is_multiple_of(group) || scales.len() != expected_scales {
            return Err(format!(
                "int8 gpu layer {n}x{k} (group {group}) does not match its pack"
            ));
        }
        let codes_buf = gpu.upload_pod(code_bytes, true)?;
        let scales_buf = gpu.upload_pod(scales, true)?;
        Ok(Self {
            weights: LayerWeights::Int8 {
                codes: Arc::new(codes_buf),
                scales: Arc::new(scales_buf),
                layout: Int8Layout {
                    group_shift,
                    run_shift,
                },
            },
            bias: Self::upload_bias(gpu, n, bias)?,
            n,
            k,
        })
    }

    pub(crate) fn ternary(
        n: usize,
        k: usize,
        codes: &[u32],
        scales: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self, String> {
        let _ = i32::try_from(n).map_err(|_| format!("Metal layer {n} rows overflow i32"))?;
        let _ = i32::try_from(k).map_err(|_| format!("Metal layer {k} cols overflow i32"))?;
        let gpu = MetalGpu::get()?;
        let words = k / 16;
        let groups = k / 128;
        if !k.is_multiple_of(128)
            || n.checked_mul(words) != Some(codes.len())
            || n.checked_mul(groups) != Some(scales.len())
        {
            return Err(format!("ternary gpu layer {n}x{k} does not match its pack"));
        }
        let codes_buf = gpu.upload_pod(codes, true)?;
        let scales_buf = gpu.upload_pod(scales, true)?;
        Ok(Self {
            weights: LayerWeights::Ternary {
                codes: Arc::new(codes_buf),
                scales: Arc::new(scales_buf),
            },
            bias: Self::upload_bias(gpu, n, bias)?,
            n,
            k,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.n
    }

    pub(crate) fn cols(&self) -> usize {
        self.k
    }

    pub(crate) fn weights(&self) -> &LayerWeights {
        &self.weights
    }

    pub(crate) fn bias(&self) -> Option<&Arc<MetalBuf>> {
        self.bias.as_ref()
    }

    pub(crate) fn forward(&self, x: &[f32], rows: usize, relu: bool) -> Result<Buf, String> {
        let gpu = MetalGpu::get()?;
        if rows == 0 || self.n == 0 {
            return Ok(Buf::scratch(0));
        }
        let x_elems = rows
            .checked_mul(self.k)
            .ok_or_else(|| format!("Metal forward {rows}x{} overflows", self.k))?;
        let y_elems = rows
            .checked_mul(self.n)
            .ok_or_else(|| format!("Metal forward {rows}x{} overflows", self.n))?;
        if x.len() < x_elems {
            return Err(format!("Metal input len {} < {x_elems}", x.len()));
        }
        let m_i32 = i32::try_from(rows).map_err(|_| "rows overflow i32".to_string())?;
        let n_i32 = i32::try_from(self.n).map_err(|_| "n overflow i32".to_string())?;
        let k_i32 = i32::try_from(self.k).map_err(|_| "k overflow i32".to_string())?;

        let x_f32_bytes = x_elems
            .checked_mul(4)
            .ok_or_else(|| "Metal input byte size overflows".to_string())?;
        let x_f16_bytes = x_elems
            .checked_mul(2)
            .ok_or_else(|| "Metal input f16 byte size overflows".to_string())?;
        let y_f32_bytes = y_elems
            .checked_mul(4)
            .ok_or_else(|| "Metal output byte size overflows".to_string())?;

        let mut scratch = gpu.scratch.lock();
        StandaloneScratch::ensure(&mut scratch.x_f32, gpu, x_f32_bytes)?
            .write_pod(0, &x[..x_elems]);
        let _ = StandaloneScratch::ensure(&mut scratch.x_f16, gpu, x_f16_bytes)?;
        let _ = StandaloneScratch::ensure(&mut scratch.y_f32, gpu, y_f32_bytes)?;
        let x_f32 = scratch.x_f32.as_ref().expect("allocated");
        let x_f16 = scratch.x_f16.as_ref().expect("allocated");
        let y_f32 = scratch.y_f32.as_ref().expect("allocated");

        let cb = gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;
        let params = GemmParams {
            m: m_i32,
            n: n_i32,
            k: k_i32,
            valid_rows: m_i32,
            scale: 1.0,
            pad: [0; 3],
        };
        let epi = if relu { Epi::ReluFloat } else { Epi::Float };
        let bias = self.bias.as_deref().map(|b| (b, 0));
        match &self.weights {
            LayerWeights::F16(w) => {
                gpu.encode_f32_to_f16(&enc, (x_f32, 0), (x_f16, 0), x_elems)?;
                gpu.encode_gemm(
                    &enc,
                    (x_f16, 0),
                    (w, 0),
                    bias,
                    (y_f32, 0),
                    params,
                    epi,
                    false,
                )?;
            }
            LayerWeights::Int8 {
                codes,
                scales,
                layout,
            } => {
                gpu.encode_f32_to_f16(&enc, (x_f32, 0), (x_f16, 0), x_elems)?;
                gpu.encode_gemm_int8(
                    &enc,
                    (x_f16, 0),
                    (codes, 0),
                    (scales, 0),
                    *layout,
                    bias,
                    (y_f32, 0),
                    params,
                    epi,
                    false,
                )?;
            }
            LayerWeights::Ternary { codes, scales } => {
                gpu.encode_quantize_g128_f32_to_half(&enc, (x_f32, 0), (x_f16, 0), rows, self.k)?;
                gpu.encode_gemm_ternary_raw(
                    &enc,
                    (x_f16, 0),
                    (codes, 0),
                    (scales, 0),
                    bias,
                    (y_f32, 0),
                    params,
                    epi,
                    false,
                )?;
            }
        }
        enc.finish();
        let _ = MetalGpu::commit(cb).wait()?;
        let mut out = Buf::scratch(y_elems);
        y_f32.read_pod(0, &mut out);
        Ok(out)
    }

    pub(crate) fn forward_gelu_pair(
        &self,
        second: &Self,
        x: &[f32],
        rows: usize,
    ) -> Result<Buf, String> {
        let gpu = MetalGpu::get()?;
        if second.k != self.n {
            return Err(format!(
                "Metal gelu pair shape mismatch: {} -> {}",
                self.n, second.k
            ));
        }
        if rows == 0 || second.n == 0 {
            return Ok(Buf::scratch(0));
        }
        if self.n == 0 {
            return Err("ffn intermediate width is zero".into());
        }
        let x_elems = rows
            .checked_mul(self.k)
            .ok_or_else(|| "Metal pair input overflows".to_string())?;
        let mid_elems = rows
            .checked_mul(self.n)
            .ok_or_else(|| "Metal pair hidden overflows".to_string())?;
        let y_elems = rows
            .checked_mul(second.n)
            .ok_or_else(|| "Metal pair output overflows".to_string())?;
        if x.len() < x_elems {
            return Err(format!("Metal input len {} < {x_elems}", x.len()));
        }
        let m_i32 = i32::try_from(rows).map_err(|_| "rows overflow i32".to_string())?;
        let n1_i32 = i32::try_from(self.n).map_err(|_| "n overflow i32".to_string())?;
        let k1_i32 = i32::try_from(self.k).map_err(|_| "k overflow i32".to_string())?;
        let n2_i32 = i32::try_from(second.n).map_err(|_| "n overflow i32".to_string())?;
        let k2_i32 = i32::try_from(second.k).map_err(|_| "k overflow i32".to_string())?;

        let x_f32_bytes = x_elems
            .checked_mul(4)
            .ok_or_else(|| "Metal pair input byte size overflows".to_string())?;
        let x_f16_bytes = x_elems
            .checked_mul(2)
            .ok_or_else(|| "Metal pair input f16 byte size overflows".to_string())?;
        let mid_f16_bytes = mid_elems
            .checked_mul(2)
            .ok_or_else(|| "Metal pair hidden byte size overflows".to_string())?;
        let y_f32_bytes = y_elems
            .checked_mul(4)
            .ok_or_else(|| "Metal pair output byte size overflows".to_string())?;
        let second_needs_q = matches!(second.weights, LayerWeights::Ternary { .. });

        let mut scratch = gpu.scratch.lock();
        StandaloneScratch::ensure(&mut scratch.x_f32, gpu, x_f32_bytes)?
            .write_pod(0, &x[..x_elems]);
        let _ = StandaloneScratch::ensure(&mut scratch.x_f16, gpu, x_f16_bytes)?;
        let _ = StandaloneScratch::ensure(&mut scratch.mid_f16, gpu, mid_f16_bytes)?;
        let _ = StandaloneScratch::ensure(&mut scratch.y_f32, gpu, y_f32_bytes)?;
        if second_needs_q {
            let _ = StandaloneScratch::ensure(&mut scratch.xq_f16, gpu, mid_f16_bytes)?;
        }
        let x_f32 = scratch.x_f32.as_ref().expect("allocated");
        let x_f16 = scratch.x_f16.as_ref().expect("allocated");
        let mid_f16 = scratch.mid_f16.as_ref().expect("allocated");
        let xq_f16 = scratch.xq_f16.as_ref();
        let y_f32 = scratch.y_f32.as_ref().expect("allocated");

        let cb = gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;
        let p1 = GemmParams {
            m: m_i32,
            n: n1_i32,
            k: k1_i32,
            valid_rows: m_i32,
            scale: 1.0,
            pad: [0; 3],
        };
        let b1 = self.bias.as_deref().map(|b| (b, 0));
        match &self.weights {
            LayerWeights::F16(w) => {
                gpu.encode_f32_to_f16(&enc, (x_f32, 0), (x_f16, 0), x_elems)?;
                gpu.encode_gemm(
                    &enc,
                    (x_f16, 0),
                    (w, 0),
                    b1,
                    (mid_f16, 0),
                    p1,
                    Epi::GeluExactHalf,
                    false,
                )?;
            }
            LayerWeights::Int8 {
                codes,
                scales,
                layout,
            } => {
                gpu.encode_f32_to_f16(&enc, (x_f32, 0), (x_f16, 0), x_elems)?;
                gpu.encode_gemm_int8(
                    &enc,
                    (x_f16, 0),
                    (codes, 0),
                    (scales, 0),
                    *layout,
                    b1,
                    (mid_f16, 0),
                    p1,
                    Epi::GeluExactHalf,
                    false,
                )?;
            }
            LayerWeights::Ternary { codes, scales } => {
                gpu.encode_quantize_g128_f32_to_half(&enc, (x_f32, 0), (x_f16, 0), rows, self.k)?;
                gpu.encode_gemm_ternary_raw(
                    &enc,
                    (x_f16, 0),
                    (codes, 0),
                    (scales, 0),
                    b1,
                    (mid_f16, 0),
                    p1,
                    Epi::GeluExactHalf,
                    false,
                )?;
            }
        }

        let p2 = GemmParams {
            m: m_i32,
            n: n2_i32,
            k: k2_i32,
            valid_rows: m_i32,
            scale: 1.0,
            pad: [0; 3],
        };
        let b2 = second.bias.as_deref().map(|b| (b, 0));
        gpu.encode_mat(
            &enc,
            &second.weights,
            b2,
            (mid_f16, 0),
            xq_f16.map(|b| (b, 0)),
            (y_f32, 0),
            p2,
            Epi::Float,
            false,
        )?;
        enc.finish();
        let _ = MetalGpu::commit(cb).wait()?;
        let mut out = Buf::scratch(y_elems);
        y_f32.read_pod(0, &mut out);
        Ok(out)
    }
}

fn compile_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    name: &'static str,
    ints: &[(usize, i32)],
    bools: &[(usize, bool)],
) -> Result<Pipe, String> {
    let ns_name = NSString::from_str(name);
    let constants = MTLFunctionConstantValues::new();
    for &(idx, val) in ints {
        let ptr = NonNull::from(&val).cast::<c_void>();
        // SAFETY: `val` is a valid initialized `i32` for the duration of the call.
        unsafe { constants.setConstantValue_type_atIndex(ptr, MTLDataType::Int, idx) };
    }
    for &(idx, val) in bools {
        let ptr = NonNull::from(&val).cast::<c_void>();
        // SAFETY: `val` is a valid initialized `bool` (1 byte) matching `MTLDataType::Bool`.
        unsafe { constants.setConstantValue_type_atIndex(ptr, MTLDataType::Bool, idx) };
    }
    let func = lib
        .newFunctionWithName_constantValues_error(&ns_name, &constants)
        .map_err(|e| {
            format!(
                "Metal function `{name}` specialization failed: {}",
                e.localizedDescription()
            )
        })?;
    let state = device
        .newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| {
            format!(
                "Metal pipeline `{name}` compilation failed: {}",
                e.localizedDescription()
            )
        })?;
    Ok(SendObj(state))
}

fn compile_options(version: Option<MTLLanguageVersion>) -> Retained<MTLCompileOptions> {
    let opts = MTLCompileOptions::new();
    if let Some(v) = version {
        opts.setLanguageVersion(v);
    }
    if opts.respondsToSelector(objc2::sel!(setMathMode:)) {
        opts.setMathMode(MTLMathMode::Fast);
    } else {
        #[allow(deprecated)]
        opts.setFastMathEnabled(true);
    }
    opts
}

pub(crate) fn set_buf(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    buf: &MetalBuf,
    offset: usize,
    index: usize,
) {
    debug_assert!(offset <= buf.len());
    // SAFETY: `buf` is a valid live `MTLBuffer` owned by the caller across command submission.
    unsafe { enc.setBuffer_offset_atIndex(Some(&buf.raw), buf.base + offset, index) };
}

pub(crate) fn set_bytes<T: bytemuck::NoUninit>(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    value: &T,
    index: usize,
) {
    let ptr = NonNull::from(value).cast::<c_void>();
    // SAFETY: `T: bytemuck::NoUninit` ensures initialized bytes without padding, and Metal
    // copies `size_of::<T>()` bytes immediately from `ptr`.
    unsafe { enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index) };
}

pub(crate) fn set_tg_mem(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    bytes: usize,
    index: usize,
) {
    let aligned = bytes.max(16).div_ceil(16) * 16;
    // SAFETY: `aligned` is a non-zero multiple of 16 bytes matching Metal threadgroup alignment.
    unsafe { enc.setThreadgroupMemoryLength_atIndex(aligned, index) };
}

pub(crate) fn dispatch_tg(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    grid: (usize, usize, usize),
    tg: (usize, usize, usize),
) {
    if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
        return;
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: grid.0,
            height: grid.1,
            depth: grid.2,
        },
        MTLSize {
            width: tg.0,
            height: tg.1,
            depth: tg.2,
        },
    );
}

/// Metal 4 `mpp::tensor_ops::matmul2d` tile selector shared by fp16 and native per-row `int8`.
/// Avoids `(16, 32, 4)` and `(32, 16, 4)` so `Epi::Residual` never hits cross-simdgroup `+=` races.
pub(crate) fn pick_tile_m4(
    is_q8: bool,
    m: i32,
    n: i32,
    paired: bool,
) -> (usize, usize, usize, &'static str) {
    let (tm, tn, sgs) = if m <= 48 {
        if n >= 1024 {
            (32, 64, 4)
        } else {
            (16, 32, 2)
        }
    } else if m <= 160 {
        if n >= 2048 && !paired {
            (32, 64, 4)
        } else if paired {
            (32, 64, 2)
        } else {
            (32, 32, 4)
        }
    } else if m >= 256 && n >= 2048 && !paired {
        (64, 128, 4)
    } else if !paired && n >= 1024 {
        (64, 64, 4)
    } else {
        (32, 64, 2)
    };
    let name = match (is_q8, tm, tn, sgs) {
        (false, 16, 32, 2) => "gemm_m4_16x32_2",
        (false, 32, 32, 4) => "gemm_m4_32x32_4",
        (false, 32, 64, 2) => "gemm_m4_32x64_2",
        (false, 32, 64, 4) => "gemm_m4_32x64_4",
        (false, 64, 64, 4) => "gemm_m4_64x64_4",
        (false, 64, 128, 4) => "gemm_m4_64x128_4",
        (true, 16, 32, 2) => "gemm_m4_q8_16x32_2",
        (true, 32, 32, 4) => "gemm_m4_q8_32x32_4",
        (true, 32, 64, 2) => "gemm_m4_q8_32x64_2",
        (true, 32, 64, 4) => "gemm_m4_q8_32x64_4",
        (true, 64, 64, 4) => "gemm_m4_q8_64x64_4",
        (true, 64, 128, 4) => "gemm_m4_q8_64x128_4",
        (false, _, _, _) => "gemm_m4_32x64_2",
        (true, _, _, _) => "gemm_m4_q8_32x64_2",
    };
    (tm, tn, sgs, name)
}

struct TileM3Spec {
    tm: usize,
    tn: usize,
    sgs: usize,
    f16: &'static str,
    int8: &'static str,
    ternary: &'static str,
}

const TILE_M3_32X32: TileM3Spec = TileM3Spec {
    tm: 32,
    tn: 32,
    sgs: 4,
    f16: "gemm_m3_32x32_4",
    int8: "gemm_m3_int8_32x32_4",
    ternary: "gemm_m3_ternary_32x32_4",
};
const TILE_M3_32X64: TileM3Spec = TileM3Spec {
    tm: 32,
    tn: 64,
    sgs: 4,
    f16: "gemm_m3_32x64_4",
    int8: "gemm_m3_int8_32x64_4",
    ternary: "gemm_m3_ternary_32x64_4",
};
const TILE_M3_64X32: TileM3Spec = TileM3Spec {
    tm: 64,
    tn: 32,
    sgs: 4,
    f16: "gemm_m3_64x32_4",
    int8: "gemm_m3_int8_64x32_4",
    ternary: "gemm_m3_ternary_64x32_4",
};
const TILE_M3_64X64: TileM3Spec = TileM3Spec {
    tm: 64,
    tn: 64,
    sgs: 4,
    f16: "gemm_m3_64x64_4",
    int8: "gemm_m3_int8_64x64_4",
    ternary: "gemm_m3_ternary_64x64_4",
};

fn pick_tile_m3_spec(m: i32, n: i32, paired: bool) -> TileM3Spec {
    let mu = m.max(0) as usize;
    let pad64 = mu.div_ceil(64) * 64;
    let pad32 = mu.div_ceil(32) * 32;
    if paired {
        if m >= 64 {
            TILE_M3_64X32
        } else {
            TILE_M3_32X32
        }
    } else if m >= 256 && n >= 256 {
        TILE_M3_64X64
    } else if n >= 64 && (m < 64 || pad32 < pad64) {
        TILE_M3_32X64
    } else if m >= 64 {
        TILE_M3_64X32
    } else {
        TILE_M3_32X32
    }
}

/// Metal 3 `simdgroup_half8x8` tile heuristic. Prefers `64x32_4` (`RM=4, RN=2`)
/// to keep register count low, switching unpaired calls to `32x64_4` whenever a
/// 32-row tile avoids an extra half-empty 64-row band (for example `m = 129..160`).
pub(crate) fn pick_tile_m3(m: i32, n: i32, paired: bool) -> (usize, usize, usize, &'static str) {
    let spec = pick_tile_m3_spec(m, n, paired);
    (spec.tm, spec.tn, spec.sgs, spec.f16)
}

#[cfg(test)]
mod tests;
