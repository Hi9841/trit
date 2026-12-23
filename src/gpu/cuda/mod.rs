//! Native NVIDIA CUDA Driver API Tensor Core GPU backend (`sm_80+`).
//!
//! Dynamically loads `nvcuda.dll` (Windows) or `libcuda.so.1` (Unix) at runtime
//! with zero Cargo dependencies and zero build-time or runtime CUDA SDK
//! requirement. Kernels are compiled offline by `tools/cuda_ptx.py` and loaded via
//! `cuModuleLoadDataEx`.

use crate::cpu::buf::Buf;
use crate::cpu::tensors::f32_to_f16;
use parking_lot::Mutex;
use std::ffi::{c_char, c_void, CStr};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

#[cfg(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) mod audio_encoder;
#[cfg(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) mod canary;
#[cfg(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) mod causal_lm;
#[cfg(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) mod cohere_v2;
#[cfg(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) mod fastconformer;
#[cfg(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) mod moonshine;
#[cfg(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) mod whisper_decoder;

pub(crate) const FLAG_BIAS: i32 = 1;
pub(crate) const FLAG_RELU: i32 = 2;
pub(crate) const FLAG_GELU: i32 = 8;
pub(crate) const FLAG_QKV: i32 = 16;

#[cfg(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
mod imp {
    use super::*;

    const KERNELS_PTX: &[u8] = include_bytes!("kernels.ptx.z");
    const CUDA_SUCCESS: i32 = 0;
    const CUDA_ERROR_NOT_READY: i32 = 600;
    const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
    const CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: i32 = 95;
    const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;
    const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
    const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: i32 = 9;
    const CU_SHAREDMEM_CARVEOUT_MAX_SHARED: i32 = 100;
    const CU_JIT_INFO_LOG_BUFFER: i32 = 1;
    const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: i32 = 2;
    const CU_JIT_ERROR_LOG_BUFFER: i32 = 3;
    const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: i32 = 4;
    const CU_STREAM_NON_BLOCKING: u32 = 1;
    const CU_EVENT_DEFAULT: u32 = 0;
    const CU_EVENT_DISABLE_TIMING: u32 = 2;
    const CU_MEMHOSTALLOC_PORTABLE: u32 = 1;
    const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 2;
    const WAIT_LIMIT: Duration = Duration::from_secs(10);

    static WEIGHT_BYTES: AtomicU64 = AtomicU64::new(0);
    static TIMED_OUT: AtomicBool = AtomicBool::new(false);
    static CUDA_GPU: OnceLock<Result<CudaGpu, String>> = OnceLock::new();

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    struct LibHandle(*mut c_void);

    // SAFETY: The CUDA driver DLL/shared library handle is process-wide and thread-safe.
    unsafe impl Send for LibHandle {}
    // SAFETY: Same process-wide dynamic library handle guarantee.
    unsafe impl Sync for LibHandle {}

    impl LibHandle {
        fn open() -> Result<Self, String> {
            #[cfg(windows)]
            {
                const NVCUDA_W: [u16; 11] = [
                    b'n' as u16,
                    b'v' as u16,
                    b'c' as u16,
                    b'u' as u16,
                    b'd' as u16,
                    b'a' as u16,
                    b'.' as u16,
                    b'd' as u16,
                    b'l' as u16,
                    b'l' as u16,
                    0,
                ];
                // SAFETY: `NVCUDA_W` is a static NUL-terminated UTF-16 string.
                let h = unsafe { LoadLibraryW(NVCUDA_W.as_ptr()) };
                if h.is_null() {
                    Err("nvcuda.dll could not be loaded".into())
                } else {
                    Ok(Self(h))
                }
            }
            #[cfg(all(unix, not(windows)))]
            {
                // SAFETY: `c"libcuda.so.1"` is a valid NUL-terminated library name.
                let h = unsafe {
                    libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL)
                };
                if h.is_null() {
                    Err("libcuda.so.1 could not be loaded".into())
                } else {
                    Ok(Self(h))
                }
            }
        }

        fn sym(&self, name: &CStr) -> Option<*mut c_void> {
            #[cfg(windows)]
            // SAFETY: `self.0` is a loaded library handle and `name` is NUL-terminated.
            let p = unsafe { GetProcAddress(self.0, name.as_ptr()) };
            #[cfg(all(unix, not(windows)))]
            // SAFETY: `self.0` is a loaded library handle and `name` is NUL-terminated.
            let p = unsafe { libc::dlsym(self.0, name.as_ptr()) };
            if p.is_null() {
                None
            } else {
                Some(p)
            }
        }
    }

    impl Drop for LibHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                #[cfg(windows)]
                // SAFETY: `self.0` came from `LoadLibraryW` and is dropped at most once.
                unsafe {
                    let _ = FreeLibrary(self.0);
                }
                #[cfg(all(unix, not(windows)))]
                // SAFETY: `self.0` came from `libc::dlopen` and is dropped at most once.
                unsafe {
                    let _ = libc::dlclose(self.0);
                }
            }
        }
    }

    macro_rules! driver_api {
        ($($kind:ident $field:ident = $symbol:literal ($($arg:ty),*);)*) => {
            #[derive(Clone, Copy)]
            struct DriverApi {
                $($field: driver_api!(@ty $kind, unsafe extern "system" fn($($arg),*) -> i32),)*
            }

            impl DriverApi {
                fn load(lib: &LibHandle) -> Result<Self, String> {
                    Ok(Self {
                        $($field: driver_api!(@load $kind, lib, $symbol, unsafe extern "system" fn($($arg),*) -> i32),)*
                    })
                }
            }
        };
        (@ty req, $ty:ty) => { $ty };
        (@ty opt, $ty:ty) => { Option<$ty> };
        (@load opt, $lib:ident, $name:literal, $ty:ty) => {
            $lib.sym($name).map(|ptr| {
                // SAFETY: Each driver symbol below specifies its CUDA ABI signature.
                unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
            })
        };
        (@load req, $lib:ident, $name:literal, $ty:ty) => {
            driver_api!(@load opt, $lib, $name, $ty)
                .ok_or_else(|| format!("missing CUDA driver symbol {}", $name.to_string_lossy()))?
        };
    }

    driver_api! {
        req cu_init = c"cuInit" (u32);
        req cu_device_get = c"cuDeviceGet" (*mut i32, i32);
        req cu_device_get_name = c"cuDeviceGetName" (*mut c_char, i32, i32);
        req cu_device_get_attribute = c"cuDeviceGetAttribute" (*mut i32, i32, i32);
        req cu_device_primary_ctx_retain = c"cuDevicePrimaryCtxRetain" (*mut *mut c_void, i32);
        req cu_ctx_set_current = c"cuCtxSetCurrent" (*mut c_void);
        req cu_module_load_data_ex = c"cuModuleLoadDataEx" (*mut *mut c_void, *const c_void, u32, *mut i32, *mut *mut c_void);
        req cu_module_get_function = c"cuModuleGetFunction" (*mut *mut c_void, *mut c_void, *const c_char);
        req cu_mem_alloc = c"cuMemAlloc_v2" (*mut u64, usize);
        req cu_mem_free = c"cuMemFree_v2" (u64);
        req cu_mem_host_alloc = c"cuMemHostAlloc" (*mut *mut c_void, usize, u32);
        req cu_mem_free_host = c"cuMemFreeHost" (*mut c_void);
        req cu_memcpy_htod_async = c"cuMemcpyHtoDAsync_v2" (u64, *const c_void, usize, *mut c_void);
        req cu_memcpy_dtoh_async = c"cuMemcpyDtoHAsync_v2" (*mut c_void, u64, usize, *mut c_void);
        req cu_memcpy_htod = c"cuMemcpyHtoD_v2" (u64, *const c_void, usize);
        req cu_stream_create = c"cuStreamCreate" (*mut *mut c_void, u32);
        req cu_stream_destroy = c"cuStreamDestroy_v2" (*mut c_void);
        req cu_event_create = c"cuEventCreate" (*mut *mut c_void, u32);
        req cu_event_destroy = c"cuEventDestroy_v2" (*mut c_void);
        req cu_event_record = c"cuEventRecord" (*mut c_void, *mut c_void);
        req cu_event_query = c"cuEventQuery" (*mut c_void);
        req cu_event_elapsed_time = c"cuEventElapsedTime" (*mut f32, *mut c_void, *mut c_void);
        opt cu_stream_wait_event = c"cuStreamWaitEvent" (*mut c_void, *mut c_void, u32);
        req cu_launch_kernel = c"cuLaunchKernel" (*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void);
        opt cu_stream_begin_capture = c"cuStreamBeginCapture_v2" (*mut c_void, u32);
        opt cu_stream_end_capture = c"cuStreamEndCapture" (*mut c_void, *mut *mut c_void);
        opt cu_graph_instantiate_with_flags = c"cuGraphInstantiateWithFlags" (*mut *mut c_void, *mut c_void, u64);
        opt cu_graph_instantiate_v2 = c"cuGraphInstantiate_v2" (*mut *mut c_void, *mut c_void, *mut *mut c_void, *mut c_char, usize);
        opt cu_graph_destroy = c"cuGraphDestroy" (*mut c_void);
        opt cu_graph_exec_destroy = c"cuGraphExecDestroy" (*mut c_void);
        opt cu_graph_launch = c"cuGraphLaunch" (*mut c_void, *mut c_void);
        opt cu_func_set_attribute = c"cuFuncSetAttribute" (*mut c_void, i32, i32);
        opt cu_occupancy_max_active_blocks_per_mp = c"cuOccupancyMaxActiveBlocksPerMultiprocessor" (*mut i32, *mut c_void, i32, usize);
        opt cu_launch_cooperative_kernel = c"cuLaunchCooperativeKernel" (*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void);
        opt cu_memset_d32 = c"cuMemsetD32_v2" (u64, u32, usize);
        opt cu_memset_d32_async = c"cuMemsetD32Async" (u64, u32, usize, *mut c_void);
    }

    fn get_kernel(
        api: &DriverApi,
        module: *mut c_void,
        name: &CStr,
    ) -> Result<*mut c_void, String> {
        let mut fn_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `module` is a loaded `CUmodule` and `name` is NUL-terminated.
        let rc = unsafe { (api.cu_module_get_function)(&mut fn_ptr, module, name.as_ptr()) };
        if rc != CUDA_SUCCESS || fn_ptr.is_null() {
            Err(format!(
                "cuModuleGetFunction({}) failed ({rc})",
                name.to_string_lossy()
            ))
        } else {
            Ok(fn_ptr)
        }
    }

    macro_rules! cuda_kernels {
        ($($kernel:ident,)*) => {
            #[derive(Clone, Copy)]
            pub(crate) struct CudaFns {
                $(pub $kernel: *mut c_void,)*
            }
            impl CudaFns {
                fn load(api: &DriverApi, module: *mut c_void) -> Result<Self, String> {
                    Ok(Self {
                        $($kernel: get_kernel(api, module, CStr::from_bytes_with_nul(
                            concat!(stringify!($kernel), "\0").as_bytes()
                        ).expect("kernel name"))?,)*
                    })
                }
            }
        };
    }

    cuda_kernels! {
        gemm_f16_tc,
        gemm_f16_tc_32x64,
        gemm_f16_tc_f16out,
        gemm_int8_tc_g128,
        gemm_int8_tc_g128_32x64,
        gemm_int8_tc_g128_128x64,
        gemm_int8_tc_g32,
        gemm_int8_tc_g32_64x128,
        gemm_int8_tc_g32_64x128_f16out,
        gemm_int8_tc_g32_128x128,
        gemm_int8_tc_g32_128x128_f16out,
        gemm_int8_tc_g32_32x64,
        gemm_int8_tc_g32_32x32,
        gemm_int8_tc_g32_64x32,
        gemm_int8_tc_g32_128x64,
        gemm_int8_tc_g32_f16out_32x64,
        gemm_int8_tc_g128_f16out,
        gemm_int8_tc_g32_f16out,
        gemm_ternary_tc,
        gemm_ternary_tc_32x64,
        flash_attn_f16_tc,
        rel_pos_flash_attn_hd64,
        rel_pos_flash_attn_hd128,
        rel_pos_flash_attn_gen,
        quantize_i8,
        layer_norm_f32,
        ln_quant_i8,
        ln_silu_quant_i8,
        residual_scale_ln_f32,
        residual_ln_then_ln_quant_i8,
        residual_scale_ln_quant_i8,
        add_embed_positions_ln_f32,
        add_embed_positions_ln_quant_i8,
        gather_add_embed_f32,
        gather_embed_ln_f32,
        gather_embed_ln_quant_i8,
        silu_f32,
        silu_quant_i8,
        gelu_quant_i8,
        glu_f32,
        dw_conv1d_bn_silu_f32,
        dw_conv1d_bn_silu_quant_i8,
        sub_conv0_relu_f32,
        sub_dw_conv2d_f32,
        sub_gemm_f32,
        apply_scale_f32,
        add_f32_inplace,
        conv_columns_f32,
        f32_to_f16_kernel,
        wd_transpose_scales_f16,
        wd_transpose_scales_f32,
        wd_megakernel_m1,
        wd_megakernel_m5,
        wd_megakernel_m8,
        wd_beam_megakernel_m5,
        clm_megakernel_m1,
        clm_megakernel_m6,
        clm_megakernel_tc16,
        clm_megakernel_tc32,
        tdt_greedy_megakernel,
        cohere2_sub_conv0_silu_f32,
        cohere2_sub_dw2d_f32,
        cohere2_silu_mask_f32,
        cohere2_sub_flatten_f32,
        rmsnorm_f32,
        rmsnorm_quant_i8,
        res_scale_rmsnorm_f32,
        res_scale_rmsnorm_quant_i8,
        swiglu_f32,
        swiglu_quant_i8,
        cohere2_glu_mask_f32,
        cohere2_qk_norm_rope_f16,
        cohere2_flash_attn_hd160,
        cohere2_flash_attn_hd128,
        cohere2_flash_attn_hd96,
        cohere2_cross_kv_knorm_f16,
        cohere2_dec_megakernel_hd128,
        cohere2_dec_megakernel_hd64,
        canary_dec_megakernel,
        im2col_1d_f32,
        ms_conv1_tanh_f32,
        ms_gn1_stats_f32,
        ms_gn1_apply_f32,
        ms_rope_qk_f32,
        ms_full_attn_f32,
        ms_dec_megakernel,
    }

    // SAFETY: CUDA `CUfunction` handles belong to the loaded `CUmodule` and are thread-safe to launch.
    unsafe impl Send for CudaFns {}
    // SAFETY: Same `CUmodule` handle thread-safety guarantee.
    unsafe impl Sync for CudaFns {}

    impl fmt::Debug for CudaFns {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("CudaFns").finish_non_exhaustive()
        }
    }

    /// RAII wrapper around a CUDA device allocation (`CUdeviceptr`).
    pub(crate) struct CudaBuf {
        ptr: u64,
        bytes: usize,
        is_weight: bool,
    }

    impl fmt::Debug for CudaBuf {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("CudaBuf")
                .field("ptr", &format_args!("{:#x}", self.ptr))
                .field("bytes", &self.bytes)
                .field("is_weight", &self.is_weight)
                .finish()
        }
    }

    impl CudaBuf {
        pub(crate) fn ptr(&self) -> u64 {
            self.ptr
        }

        pub(crate) fn bytes(&self) -> usize {
            self.bytes
        }
    }

    impl Drop for CudaBuf {
        fn drop(&mut self) {
            if self.ptr != 0 {
                if self.is_weight {
                    WEIGHT_BYTES.fetch_sub(self.bytes as u64, Ordering::Relaxed);
                }
                if let Some(Ok(gpu)) = CUDA_GPU.get() {
                    let _ = gpu.set_current();
                    // SAFETY: `self.ptr` was allocated by `cuMemAlloc_v2` on `gpu`'s context.
                    unsafe {
                        let _ = (gpu.api.cu_mem_free)(self.ptr);
                    }
                }
            }
        }
    }

    /// RAII wrapper around page-locked host memory (`cuMemHostAlloc`).
    pub(crate) struct PinnedBuf {
        ptr: *mut u8,
        cap: usize,
    }

    // SAFETY: `PinnedBuf` owns its pinned host allocation exclusively.
    unsafe impl Send for PinnedBuf {}
    // SAFETY: Access is synchronized by the enclosing `Mutex`.
    unsafe impl Sync for PinnedBuf {}

    impl fmt::Debug for PinnedBuf {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("PinnedBuf")
                .field("cap", &self.cap)
                .finish_non_exhaustive()
        }
    }

    impl PinnedBuf {
        pub(crate) fn cap(&self) -> usize {
            self.cap
        }

        pub(crate) fn as_ptr(&self) -> *const u8 {
            self.ptr
        }

        pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
            self.ptr
        }

        pub(crate) fn as_mut_bytes(&mut self, len: usize) -> &mut [u8] {
            assert!(len <= self.cap);
            // SAFETY: `self.ptr` points to `self.cap` valid writable bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
        }

        pub(crate) fn as_f32_slice(&self, elems: usize) -> &[f32] {
            assert!(elems * 4 <= self.cap);
            // SAFETY: `cuMemHostAlloc` returns page-aligned memory valid for `f32` reads up to `cap`.
            unsafe { std::slice::from_raw_parts(self.ptr.cast::<f32>(), elems) }
        }
    }

    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                if let Some(Ok(gpu)) = CUDA_GPU.get() {
                    let _ = gpu.set_current();
                    // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc`.
                    unsafe {
                        let _ = (gpu.api.cu_mem_free_host)(self.ptr.cast());
                    }
                }
            }
        }
    }

    /// RAII wrapper around a non-blocking `CUstream`.
    pub(crate) struct CudaStream(*mut c_void);

    // SAFETY: `CUstream` handles are thread-safe to synchronize or destroy under external locking.
    unsafe impl Send for CudaStream {}
    // SAFETY: Same `CUstream` thread-safety guarantee.
    unsafe impl Sync for CudaStream {}

    impl fmt::Debug for CudaStream {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("CudaStream").finish_non_exhaustive()
        }
    }

    impl CudaStream {
        pub(crate) fn raw(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for CudaStream {
        fn drop(&mut self) {
            if !self.0.is_null() {
                if let Some(Ok(gpu)) = CUDA_GPU.get() {
                    let _ = gpu.set_current();
                    // SAFETY: `self.0` was created by `cuStreamCreate`.
                    unsafe {
                        let _ = (gpu.api.cu_stream_destroy)(self.0);
                    }
                }
            }
        }
    }

    /// RAII wrapper around a `CUevent`.
    pub(crate) struct CudaEvent(*mut c_void);

    // SAFETY: `CUevent` handles are thread-safe under external locking.
    unsafe impl Send for CudaEvent {}
    // SAFETY: Same `CUevent` thread-safety guarantee.
    unsafe impl Sync for CudaEvent {}

    impl fmt::Debug for CudaEvent {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("CudaEvent").finish_non_exhaustive()
        }
    }

    impl CudaEvent {
        pub(crate) fn raw(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for CudaEvent {
        fn drop(&mut self) {
            if !self.0.is_null() {
                if let Some(Ok(gpu)) = CUDA_GPU.get() {
                    let _ = gpu.set_current();
                    // SAFETY: `self.0` was created by `cuEventCreate`.
                    unsafe {
                        let _ = (gpu.api.cu_event_destroy)(self.0);
                    }
                }
            }
        }
    }

    /// RAII wrapper around an instantiated `CUgraphExec`.
    pub(crate) struct CudaGraphExec {
        exec: *mut c_void,
    }

    // SAFETY: `CUgraphExec` is launched serially on the owning encoder's stream under its `Mutex`.
    unsafe impl Send for CudaGraphExec {}
    // SAFETY: Same `CUgraphExec` synchronization guarantee.
    unsafe impl Sync for CudaGraphExec {}

    impl fmt::Debug for CudaGraphExec {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("CudaGraphExec").finish_non_exhaustive()
        }
    }

    impl Drop for CudaGraphExec {
        fn drop(&mut self) {
            if !self.exec.is_null() {
                if let Some(Ok(gpu)) = CUDA_GPU.get() {
                    if let Some(destroy) = gpu.api.cu_graph_exec_destroy {
                        let _ = gpu.set_current();
                        // SAFETY: `self.exec` was instantiated by `cuGraphInstantiate*`.
                        unsafe {
                            let _ = destroy(self.exec);
                        }
                    }
                }
            }
        }
    }

    /// Helper for optional `TRIT_GPU_PROFILE=1` CUDA event timings.
    pub(crate) struct CudaProfiler {
        events: Vec<(&'static str, CudaEvent)>,
    }

    impl CudaProfiler {
        pub(crate) fn new() -> Self {
            Self { events: Vec::new() }
        }

        pub(crate) fn mark(&mut self, gpu: &CudaGpu, stream: *mut c_void, label: &'static str) {
            if !profile_enabled() {
                return;
            }
            if let Ok(ev) = gpu.create_event(true) {
                if gpu.record_event(ev.raw(), stream).is_ok() {
                    self.events.push((label, ev));
                }
            }
        }

        pub(crate) fn report(&self, gpu: &CudaGpu) {
            if self.events.len() < 2 {
                return;
            }
            let mut totals: Vec<(&'static str, f64)> = Vec::new();
            let mut sum = 0.0f64;
            for i in 0..self.events.len() - 1 {
                let mut ms = 0.0f32;
                // SAFETY: both events were recorded on the completed stream.
                let rc = unsafe {
                    (gpu.api.cu_event_elapsed_time)(
                        &mut ms,
                        self.events[i].1.raw(),
                        self.events[i + 1].1.raw(),
                    )
                };
                if rc != CUDA_SUCCESS {
                    continue;
                }
                let ms_f64 = f64::from(ms);
                sum += ms_f64;
                if let Some(slot) = totals.iter_mut().find(|item| item.0 == self.events[i].0) {
                    slot.1 += ms_f64;
                } else {
                    totals.push((self.events[i].0, ms_f64));
                }
            }
            totals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            crate::log(&format!("gpu profile {sum:.1} ms"));
            for (name, ms) in totals {
                crate::log(&format!("gpu profile {name} {ms:.1} ms"));
            }
        }
    }

    struct WorkScratch {
        stream: CudaStream,
        wait_ev: CudaEvent,
        in_pin: Option<PinnedBuf>,
        out_pin: Option<PinnedBuf>,
        d_x: Option<CudaBuf>,
        d_xq: Option<CudaBuf>,
        d_xs: Option<CudaBuf>,
        d_mid: Option<CudaBuf>,
        d_y: Option<CudaBuf>,
    }

    impl WorkScratch {
        fn clear(&mut self) {
            self.in_pin = None;
            self.out_pin = None;
            self.d_x = None;
            self.d_xq = None;
            self.d_xs = None;
            self.d_mid = None;
            self.d_y = None;
        }
    }

    /// Process-wide native CUDA Tensor Core context and loaded PTX kernels.
    pub(crate) struct CudaGpu {
        _lib: LibHandle,
        api: DriverApi,
        ctx: *mut c_void,
        _module: *mut c_void,
        fns: CudaFns,
        path: String,
        sm_count: u32,
        max_optin_smem: u32,
        cooperative_launch: bool,
        dummy_bias: u64,
        work: Mutex<WorkScratch>,
    }

    // SAFETY: `ctx`, `module`, and `stream` belong to the primary context; all accesses bind `ctx`
    // via `cuCtxSetCurrent` and serialize mutable pool work behind `Mutex`.
    unsafe impl Send for CudaGpu {}
    // SAFETY: Same primary context synchronization guarantee.
    unsafe impl Sync for CudaGpu {}

    impl fmt::Debug for CudaGpu {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("CudaGpu")
                .field("path", &self.path)
                .finish_non_exhaustive()
        }
    }

    impl CudaGpu {
        pub(crate) fn get() -> Result<&'static CudaGpu, String> {
            if TIMED_OUT.load(Ordering::Relaxed) {
                return Err("CUDA timed out earlier; falling back to CPU".into());
            }
            match CUDA_GPU.get_or_init(Self::open) {
                Ok(gpu) => Ok(gpu),
                Err(err) => Err(err.clone()),
            }
        }

        fn open() -> Result<Self, String> {
            let lib = LibHandle::open()?;
            let api = DriverApi::load(&lib)?;

            // SAFETY: `cuInit(0)` initializes the CUDA Driver API.
            let rc = unsafe { (api.cu_init)(0) };
            if rc != CUDA_SUCCESS {
                return Err(format!("cuInit failed ({rc})"));
            }

            let mut dev = 0i32;
            // SAFETY: `dev` is a valid out-pointer.
            let rc = unsafe { (api.cu_device_get)(&mut dev, 0) };
            if rc != CUDA_SUCCESS {
                return Err(format!("cuDeviceGet(0) failed ({rc})"));
            }

            let mut major = 0i32;
            let mut minor = 0i32;
            // SAFETY: `dev` is valid and pointers are writable.
            let rc_maj = unsafe {
                (api.cu_device_get_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                )
            };
            // SAFETY: `dev` is valid and pointers are writable.
            let rc_min = unsafe {
                (api.cu_device_get_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                )
            };
            if rc_maj != CUDA_SUCCESS || rc_min != CUDA_SUCCESS {
                return Err("failed to query CUDA compute capability".into());
            }
            if major < 8 {
                return Err(format!(
                    "CUDA device sm_{major}{minor} below required sm_80"
                ));
            }

            let mut name_buf = [0 as c_char; 256];
            // SAFETY: `name_buf` is 256 bytes and `dev` is valid.
            let rc = unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev) };
            let dev_name = if rc == CUDA_SUCCESS {
                // SAFETY: `cuDeviceGetName` NUL-terminates within 256 bytes.
                unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                    .to_string_lossy()
                    .trim()
                    .to_string()
            } else {
                "NVIDIA CUDA GPU".to_string()
            };

            let mut ctx: *mut c_void = std::ptr::null_mut();
            // SAFETY: `ctx` is a valid out-pointer and `dev` is valid.
            let rc = unsafe { (api.cu_device_primary_ctx_retain)(&mut ctx, dev) };
            if rc != CUDA_SUCCESS || ctx.is_null() {
                return Err(format!("cuDevicePrimaryCtxRetain failed ({rc})"));
            }
            // SAFETY: `ctx` was just retained.
            let rc = unsafe { (api.cu_ctx_set_current)(ctx) };
            if rc != CUDA_SUCCESS {
                return Err(format!("cuCtxSetCurrent failed ({rc})"));
            }

            let mut ptx_z = miniz_oxide::inflate::decompress_to_vec_zlib(KERNELS_PTX)
                .map_err(|_| "invalid bundled CUDA PTX")?;
            ptx_z.push(0);

            let mut info_log = [0u8; 4096];
            let mut err_log = [0u8; 4096];
            let mut opts = [
                CU_JIT_INFO_LOG_BUFFER,
                CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                CU_JIT_ERROR_LOG_BUFFER,
                CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            ];
            let mut vals: [*mut c_void; 4] = [
                info_log.as_mut_ptr().cast(),
                std::ptr::without_provenance_mut(info_log.len()),
                err_log.as_mut_ptr().cast(),
                std::ptr::without_provenance_mut(err_log.len()),
            ];
            let mut module: *mut c_void = std::ptr::null_mut();
            // SAFETY: `ptx_z` is NUL-terminated PTX and option buffers match their sizes.
            let rc = unsafe {
                (api.cu_module_load_data_ex)(
                    &mut module,
                    ptx_z.as_ptr().cast(),
                    opts.len() as u32,
                    opts.as_mut_ptr(),
                    vals.as_mut_ptr(),
                )
            };
            if rc != CUDA_SUCCESS || module.is_null() {
                let err_len = err_log
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(err_log.len());
                let detail = String::from_utf8_lossy(&err_log[..err_len]);
                return Err(format!("cuModuleLoadDataEx failed ({rc}): {detail}"));
            }

            let fns = CudaFns::load(&api, module)?;

            let mut work_stream: *mut c_void = std::ptr::null_mut();
            // SAFETY: primary context is current on this thread.
            let rc = unsafe { (api.cu_stream_create)(&mut work_stream, CU_STREAM_NON_BLOCKING) };
            if rc != CUDA_SUCCESS || work_stream.is_null() {
                return Err(format!("cuStreamCreate work failed ({rc})"));
            }

            let mut wait_ev: *mut c_void = std::ptr::null_mut();
            // SAFETY: primary context is current on this thread.
            let rc = unsafe { (api.cu_event_create)(&mut wait_ev, CU_EVENT_DISABLE_TIMING) };
            if rc != CUDA_SUCCESS || wait_ev.is_null() {
                return Err(format!("cuEventCreate failed ({rc})"));
            }

            let mut dummy_bias = 0u64;
            // SAFETY: primary context is current; 16-byte dummy bias pointer.
            let rc = unsafe { (api.cu_mem_alloc)(&mut dummy_bias, 16) };
            if rc != CUDA_SUCCESS || dummy_bias == 0 {
                return Err(format!("cuMemAlloc dummy failed ({rc})"));
            }
            let zeros = [0u8; 16];
            // SAFETY: `dummy_bias` is 16 valid device bytes.
            let _ = unsafe { (api.cu_memcpy_htod)(dummy_bias, zeros.as_ptr().cast(), 16) };

            let mut sm_count = 0i32;
            let mut max_smem = 49152i32;
            let mut max_optin = 0i32;
            let mut coop = 0i32;
            // SAFETY: `dev` is valid and all out-pointers are writable.
            unsafe {
                let _ = (api.cu_device_get_attribute)(
                    &mut sm_count,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    dev,
                );
                let _ = (api.cu_device_get_attribute)(
                    &mut max_smem,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                    dev,
                );
                let _ = (api.cu_device_get_attribute)(
                    &mut max_optin,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                    dev,
                );
                let _ = (api.cu_device_get_attribute)(
                    &mut coop,
                    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
                    dev,
                );
            }
            let sm_count = sm_count.max(1) as u32;
            let max_optin_smem = max_optin.max(max_smem).max(49152) as u32;
            let cooperative_launch = coop != 0 && api.cu_launch_cooperative_kernel.is_some();

            let path = format!("{dev_name}, CUDA sm_{major}{minor}, f16+i8 TC");
            Ok(Self {
                _lib: lib,
                api,
                ctx,
                _module: module,
                fns,
                path,
                sm_count,
                max_optin_smem,
                cooperative_launch,
                dummy_bias,
                work: Mutex::new(WorkScratch {
                    stream: CudaStream(work_stream),
                    wait_ev: CudaEvent(wait_ev),
                    in_pin: None,
                    out_pin: None,
                    d_x: None,
                    d_xq: None,
                    d_xs: None,
                    d_mid: None,
                    d_y: None,
                }),
            })
        }

        pub(crate) fn path(&self) -> &str {
            &self.path
        }

        pub(crate) fn sm_count(&self) -> u32 {
            self.sm_count
        }

        pub(crate) fn max_optin_smem(&self) -> u32 {
            self.max_optin_smem
        }

        pub(crate) fn supports_cooperative_launch(&self) -> bool {
            self.cooperative_launch
        }

        pub(crate) fn set_max_dynamic_smem(
            &self,
            func: *mut c_void,
            bytes: u32,
        ) -> Result<(), String> {
            self.set_current()?;
            if bytes <= 24576 {
                return Ok(());
            }
            let set_attr = self
                .api
                .cu_func_set_attribute
                .ok_or_else(|| "cuFuncSetAttribute unavailable".to_string())?;
            if bytes > self.max_optin_smem {
                return Err(format!(
                    "dynamic smem {bytes} exceeds device opt-in limit {}",
                    self.max_optin_smem
                ));
            }
            if bytes <= 49152 {
                return Ok(());
            }
            // SAFETY: `func` belongs to `self._module` and primary context is current.
            let _ = unsafe {
                set_attr(
                    func,
                    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    CU_SHAREDMEM_CARVEOUT_MAX_SHARED,
                )
            };
            // SAFETY: `func` belongs to `self._module` and `bytes <= self.max_optin_smem`.
            let rc = unsafe {
                set_attr(
                    func,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                )
            };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuFuncSetAttribute(smem={bytes}) failed ({rc})"))
            }
        }

        pub(crate) fn max_active_blocks_per_sm(
            &self,
            func: *mut c_void,
            block_size: u32,
            smem_bytes: u32,
        ) -> Result<u32, String> {
            self.set_current()?;
            let occ = self
                .api
                .cu_occupancy_max_active_blocks_per_mp
                .ok_or_else(|| {
                    "cuOccupancyMaxActiveBlocksPerMultiprocessor unavailable".to_string()
                })?;
            let mut blocks = 0i32;
            // SAFETY: `func` belongs to `self._module` and `blocks` is a valid out-pointer.
            let rc = unsafe { occ(&mut blocks, func, block_size as i32, smem_bytes as usize) };
            if rc == CUDA_SUCCESS {
                Ok(blocks.max(0) as u32)
            } else {
                Err(format!(
                    "cuOccupancyMaxActiveBlocksPerMultiprocessor failed ({rc})"
                ))
            }
        }

        pub(crate) fn memset_d32(&self, dst: u64, val: u32, count: usize) -> Result<(), String> {
            if count == 0 {
                return Ok(());
            }
            self.check_alive()?;
            self.set_current()?;
            if let Some(memset) = self.api.cu_memset_d32 {
                // SAFETY: caller guarantees `dst` has at least `count * 4` device bytes.
                let rc = unsafe { memset(dst, val, count) };
                if rc == CUDA_SUCCESS {
                    return Ok(());
                }
                return Err(format!("cuMemsetD32({count}) failed ({rc})"));
            }
            let host = vec![val; count];
            // SAFETY: `dst` has at least `count * 4` device bytes.
            let rc = unsafe { (self.api.cu_memcpy_htod)(dst, host.as_ptr().cast(), count * 4) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuMemcpyHtoD memset({count}) failed ({rc})"))
            }
        }

        pub(crate) fn memset_d32_async(
            &self,
            dst: u64,
            val: u32,
            count: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            if count == 0 {
                return Ok(());
            }
            let memset = self
                .api
                .cu_memset_d32_async
                .ok_or_else(|| "cuMemsetD32Async unavailable".to_string())?;
            // SAFETY: caller guarantees `dst` has `count * 4` bytes and `stream` is valid.
            let rc = unsafe { memset(dst, val, count, stream) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuMemsetD32Async({count}) failed ({rc})"))
            }
        }

        pub(crate) fn alloc_dev_zeroed(&self, bytes: usize) -> Result<CudaBuf, String> {
            let aligned = bytes.next_multiple_of(4).max(4);
            let buf = self.alloc_dev(aligned)?;
            self.memset_d32(buf.ptr(), 0, aligned / 4)?;
            Ok(buf)
        }

        pub(crate) fn dummy_bias_ptr(&self) -> u64 {
            self.dummy_bias
        }

        pub(crate) fn check_alive(&self) -> Result<(), String> {
            if TIMED_OUT.load(Ordering::Relaxed) {
                Err("CUDA timed out earlier; falling back to CPU".into())
            } else {
                Ok(())
            }
        }

        pub(crate) fn set_current(&self) -> Result<(), String> {
            // SAFETY: `self.ctx` is the retained primary context.
            let rc = unsafe { (self.api.cu_ctx_set_current)(self.ctx) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuCtxSetCurrent failed ({rc})"))
            }
        }

        pub(crate) fn fns(&self) -> &CudaFns {
            &self.fns
        }

        pub(crate) fn create_stream(&self) -> Result<CudaStream, String> {
            self.check_alive()?;
            self.set_current()?;
            let mut s: *mut c_void = std::ptr::null_mut();
            // SAFETY: primary context is current.
            let rc = unsafe { (self.api.cu_stream_create)(&mut s, CU_STREAM_NON_BLOCKING) };
            if rc == CUDA_SUCCESS && !s.is_null() {
                Ok(CudaStream(s))
            } else {
                Err(format!("cuStreamCreate failed ({rc})"))
            }
        }

        pub(crate) fn create_event(&self, timing: bool) -> Result<CudaEvent, String> {
            self.check_alive()?;
            self.set_current()?;
            let mut ev: *mut c_void = std::ptr::null_mut();
            let flags = if timing {
                CU_EVENT_DEFAULT
            } else {
                CU_EVENT_DISABLE_TIMING
            };
            // SAFETY: primary context is current.
            let rc = unsafe { (self.api.cu_event_create)(&mut ev, flags) };
            if rc == CUDA_SUCCESS && !ev.is_null() {
                Ok(CudaEvent(ev))
            } else {
                Err(format!("cuEventCreate failed ({rc})"))
            }
        }

        pub(crate) fn record_event(
            &self,
            ev: *mut c_void,
            stream: *mut c_void,
        ) -> Result<(), String> {
            // SAFETY: `ev` and `stream` belong to `self.ctx`.
            let rc = unsafe { (self.api.cu_event_record)(ev, stream) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuEventRecord failed ({rc})"))
            }
        }

        pub(crate) fn supports_stream_wait_event(&self) -> bool {
            self.api.cu_stream_wait_event.is_some()
        }

        pub(crate) fn stream_wait_event(
            &self,
            stream: *mut c_void,
            ev: *mut c_void,
        ) -> Result<(), String> {
            let wait = self
                .api
                .cu_stream_wait_event
                .ok_or_else(|| "cuStreamWaitEvent unavailable".to_string())?;
            // SAFETY: `stream` and `ev` belong to `self.ctx`.
            let rc = unsafe { wait(stream, ev, 0) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuStreamWaitEvent failed ({rc})"))
            }
        }

        pub(crate) fn wait_stream(
            &self,
            stream: *mut c_void,
            ev: *mut c_void,
            what: &str,
        ) -> Result<(), String> {
            self.check_alive()?;
            self.set_current()?;
            // SAFETY: `ev` and `stream` belong to `self.ctx`.
            let rc = unsafe { (self.api.cu_event_record)(ev, stream) };
            if rc != CUDA_SUCCESS {
                return Err(format!("{what}: cuEventRecord failed ({rc})"));
            }
            let start = Instant::now();
            loop {
                // SAFETY: `ev` is a valid event on `self.ctx`.
                let q = unsafe { (self.api.cu_event_query)(ev) };
                if q == CUDA_SUCCESS {
                    return Ok(());
                }
                if q != CUDA_ERROR_NOT_READY {
                    return Err(format!("{what}: cuEventQuery failed ({q})"));
                }
                let elapsed = start.elapsed();
                if elapsed >= WAIT_LIMIT {
                    TIMED_OUT.store(true, Ordering::Relaxed);
                    return Err(format!("{what}: CUDA wait timed out after 10 s"));
                }
                if elapsed < Duration::from_millis(2) {
                    std::hint::spin_loop();
                } else if elapsed < Duration::from_millis(10) {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_micros(100));
                }
            }
        }

        pub(crate) fn alloc_dev(&self, bytes: usize) -> Result<CudaBuf, String> {
            self.alloc_inner(bytes, false)
        }

        pub(crate) fn alloc_weight(&self, bytes: usize) -> Result<CudaBuf, String> {
            self.alloc_inner(bytes, true)
        }

        fn alloc_inner(&self, bytes: usize, is_weight: bool) -> Result<CudaBuf, String> {
            self.check_alive()?;
            if bytes == 0 {
                return Err("CUDA allocation size cannot be zero".into());
            }
            self.set_current()?;
            let mut ptr = 0u64;
            // SAFETY: primary context is current and `bytes > 0`.
            let rc = unsafe { (self.api.cu_mem_alloc)(&mut ptr, bytes) };
            if rc != CUDA_SUCCESS || ptr == 0 {
                return Err(format!("cuMemAlloc({bytes}) failed ({rc})"));
            }
            if is_weight {
                WEIGHT_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
            }
            Ok(CudaBuf {
                ptr,
                bytes,
                is_weight,
            })
        }

        pub(crate) fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuf, String> {
            self.check_alive()?;
            if bytes == 0 {
                return Err("CUDA pinned allocation size cannot be zero".into());
            }
            self.set_current()?;
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: primary context is current and `bytes > 0`.
            let mut rc =
                unsafe { (self.api.cu_mem_host_alloc)(&mut raw, bytes, CU_MEMHOSTALLOC_PORTABLE) };
            if rc != CUDA_SUCCESS {
                // SAFETY: fallback to flags=0 on drivers/environments rejecting portable pinned pages.
                rc = unsafe { (self.api.cu_mem_host_alloc)(&mut raw, bytes, 0) };
            }
            if rc != CUDA_SUCCESS || raw.is_null() {
                return Err(format!("cuMemHostAlloc({bytes}) failed ({rc})"));
            }
            Ok(PinnedBuf {
                ptr: raw.cast(),
                cap: bytes,
            })
        }

        pub(crate) fn upload_htod(&self, dst: &CudaBuf, src: &[u8]) -> Result<(), String> {
            self.check_alive()?;
            if src.len() > dst.bytes {
                return Err(format!(
                    "upload_htod {} bytes exceeds buffer {}",
                    src.len(),
                    dst.bytes
                ));
            }
            if src.is_empty() {
                return Ok(());
            }
            self.set_current()?;
            // SAFETY: `dst` has at least `src.len()` device bytes.
            let rc = unsafe { (self.api.cu_memcpy_htod)(dst.ptr, src.as_ptr().cast(), src.len()) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuMemcpyHtoD({} bytes) failed ({rc})", src.len()))
            }
        }

        pub(crate) fn upload_htod_async(
            &self,
            dst_ptr: u64,
            src_host: *const u8,
            bytes: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: `dst_ptr` and `src_host` hold at least `bytes` valid bytes; `stream` is valid.
            let rc =
                unsafe { (self.api.cu_memcpy_htod_async)(dst_ptr, src_host.cast(), bytes, stream) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuMemcpyHtoDAsync({bytes}) failed ({rc})"))
            }
        }

        pub(crate) fn download_dtoh_async(
            &self,
            dst_host: *mut u8,
            src_ptr: u64,
            bytes: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: `dst_host` and `src_ptr` hold at least `bytes` valid bytes; `stream` is valid.
            let rc =
                unsafe { (self.api.cu_memcpy_dtoh_async)(dst_host.cast(), src_ptr, bytes, stream) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuMemcpyDtoHAsync({bytes}) failed ({rc})"))
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_kernel(
            &self,
            func: *mut c_void,
            grid: (u32, u32, u32),
            block: (u32, u32, u32),
            stream: *mut c_void,
            params: &mut [*mut c_void],
        ) -> Result<(), String> {
            self.launch_kernel_smem(func, grid, block, 0, stream, params)
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_kernel_smem(
            &self,
            func: *mut c_void,
            grid: (u32, u32, u32),
            block: (u32, u32, u32),
            smem_bytes: u32,
            stream: *mut c_void,
            params: &mut [*mut c_void],
        ) -> Result<(), String> {
            // SAFETY: caller supplies valid `func`, launch dimensions, `stream`, and matching kernel parameter pointers.
            let rc = unsafe {
                (self.api.cu_launch_kernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    smem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuLaunchKernel failed ({rc})"))
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_cooperative_kernel(
            &self,
            func: *mut c_void,
            grid: (u32, u32, u32),
            block: (u32, u32, u32),
            smem_bytes: u32,
            stream: *mut c_void,
            params: &mut [*mut c_void],
        ) -> Result<(), String> {
            let launch = self
                .api
                .cu_launch_cooperative_kernel
                .ok_or_else(|| "cuLaunchCooperativeKernel unavailable".to_string())?;
            // SAFETY: caller supplies valid `func`, co-resident grid/block/smem, `stream`, and parameter pointers.
            let rc = unsafe {
                launch(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    smem_bytes,
                    stream,
                    params.as_mut_ptr(),
                )
            };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuLaunchCooperativeKernel failed ({rc})"))
            }
        }

        pub(crate) fn capture_graph(
            &self,
            stream: *mut c_void,
            record: impl FnOnce() -> Result<(), String>,
        ) -> Result<Option<CudaGraphExec>, String> {
            if matches!(std::env::var("TRIT_CUDA_GRAPHS").as_deref(), Ok("0")) {
                return Ok(None);
            }
            let (
                Some(begin_cap),
                Some(end_cap),
                Some(graph_destroy),
                Some(_exec_destroy),
                Some(_launch),
            ) = (
                self.api.cu_stream_begin_capture,
                self.api.cu_stream_end_capture,
                self.api.cu_graph_destroy,
                self.api.cu_graph_exec_destroy,
                self.api.cu_graph_launch,
            )
            else {
                return Ok(None);
            };
            if self.api.cu_graph_instantiate_with_flags.is_none()
                && self.api.cu_graph_instantiate_v2.is_none()
            {
                return Ok(None);
            }
            self.check_alive()?;
            self.set_current()?;
            // SAFETY: `stream` belongs to `self.ctx`.
            let rc = unsafe { begin_cap(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
            if rc != CUDA_SUCCESS {
                return Ok(None);
            }
            let rec_res = record();
            let mut graph: *mut c_void = std::ptr::null_mut();
            // SAFETY: `stream` is currently capturing; always end capture even if `record()` returned `Err`.
            let end_rc = unsafe { end_cap(stream, &mut graph) };
            if let Err(err) = rec_res {
                if !graph.is_null() {
                    // SAFETY: `graph` was returned by `cuStreamEndCapture`.
                    unsafe {
                        let _ = graph_destroy(graph);
                    }
                }
                return Err(err);
            }
            if end_rc != CUDA_SUCCESS || graph.is_null() {
                return Ok(None);
            }
            let mut exec: *mut c_void = std::ptr::null_mut();
            let inst_rc = if let Some(inst_flags) = self.api.cu_graph_instantiate_with_flags {
                // SAFETY: `graph` is a valid captured `CUgraph`.
                unsafe { inst_flags(&mut exec, graph, 0) }
            } else if let Some(inst_v2) = self.api.cu_graph_instantiate_v2 {
                // SAFETY: `graph` is a valid captured `CUgraph`.
                unsafe {
                    inst_v2(
                        &mut exec,
                        graph,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        0,
                    )
                }
            } else {
                -1
            };
            // SAFETY: `graph` is no longer needed once instantiated.
            unsafe {
                let _ = graph_destroy(graph);
            }
            if inst_rc == CUDA_SUCCESS && !exec.is_null() {
                Ok(Some(CudaGraphExec { exec }))
            } else {
                Ok(None)
            }
        }

        pub(crate) fn launch_graph(
            &self,
            graph: &CudaGraphExec,
            stream: *mut c_void,
        ) -> Result<(), String> {
            let launch = self
                .api
                .cu_graph_launch
                .ok_or_else(|| "cuGraphLaunch unavailable".to_string())?;
            self.check_alive()?;
            self.set_current()?;
            // SAFETY: `graph.exec` and `stream` belong to `self.ctx`.
            let rc = unsafe { launch(graph.exec, stream) };
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(format!("cuGraphLaunch failed ({rc})"))
            }
        }

        pub(crate) fn upload_weight_bytes(&self, bytes: &[u8]) -> Result<Arc<CudaBuf>, String> {
            if bytes.is_empty() {
                return Err("CUDA weight upload cannot be empty".into());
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
            let buf = self.alloc_weight(data.len())?;
            self.upload_htod(&buf, data)?;
            Ok(Arc::new(buf))
        }

        fn ensure_dev(&self, slot: &mut Option<CudaBuf>, bytes: usize) -> Result<u64, String> {
            let need = bytes.max(16);
            if slot.as_ref().is_none_or(|b| b.bytes() < need) {
                let cap = need.next_power_of_two();
                *slot = Some(self.alloc_dev(cap)?);
            }
            Ok(slot.as_ref().expect("allocated").ptr())
        }

        fn ensure_pinned<'a>(
            &self,
            slot: &'a mut Option<PinnedBuf>,
            bytes: usize,
        ) -> Result<&'a mut PinnedBuf, String> {
            let need = bytes.max(256);
            if slot.as_ref().is_none_or(|b| b.cap() < need) {
                let cap = need.next_power_of_two();
                *slot = Some(self.alloc_pinned(cap)?);
            }
            Ok(slot.as_mut().expect("allocated"))
        }

        /// Quantizes `d_x` (`[m, k] f32`) into `d_xq` (`i8`) and `d_xs` (`f32`).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_quantize_i8(
            &self,
            stream: *mut c_void,
            d_x: u64,
            d_xq: u64,
            d_xs: u64,
            m: u32,
            k: u32,
            group_shift: u32,
            round_f16: bool,
        ) -> Result<(), String> {
            let groups = m
                .checked_mul(k >> group_shift)
                .ok_or_else(|| "CUDA quantize grid overflows".to_string())?;
            let mut a_x = d_x;
            let mut a_xq = d_xq;
            let mut a_xs = d_xs;
            let mut a_m = m as i32;
            let mut a_k = k as i32;
            let mut a_gs = group_shift as i32;
            let mut a_rf = i32::from(round_f16);
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_xq).cast(),
                (&raw mut a_xs).cast(),
                (&raw mut a_m).cast(),
                (&raw mut a_k).cast(),
                (&raw mut a_gs).cast(),
                (&raw mut a_rf).cast(),
            ];
            self.launch_kernel(
                self.fns.quantize_i8,
                (groups.div_ceil(4), 1, 1),
                (128, 1, 1),
                stream,
                &mut args,
            )
        }

        /// Applies exact GELU and quantizes `d_x` (`[m, k] f32`) into `d_xq` (`i8`) and `d_xs` (`f32`).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_gelu_quant_i8(
            &self,
            stream: *mut c_void,
            d_x: u64,
            d_xq: u64,
            d_xs: u64,
            m: u32,
            k: u32,
            group_shift: u32,
        ) -> Result<(), String> {
            let groups = m
                .checked_mul(k >> group_shift)
                .ok_or_else(|| "CUDA gelu_quant grid overflows".to_string())?;
            let mut a_x = d_x;
            let mut a_xq = d_xq;
            let mut a_xs = d_xs;
            let mut a_m = m as i32;
            let mut a_k = k as i32;
            let mut a_gs = group_shift as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_xq).cast(),
                (&raw mut a_xs).cast(),
                (&raw mut a_m).cast(),
                (&raw mut a_k).cast(),
                (&raw mut a_gs).cast(),
            ];
            self.launch_kernel(
                self.fns.gelu_quant_i8,
                (groups.div_ceil(4), 1, 1),
                (128, 1, 1),
                stream,
                &mut args,
            )
        }

        /// Converts `n` `f32` elements at `src` into packed `f16` bits at `dst`.
        pub(crate) fn launch_f32_to_f16(
            &self,
            stream: *mut c_void,
            src: u64,
            dst: u64,
            n: u32,
        ) -> Result<(), String> {
            if n == 0 {
                return Ok(());
            }
            let pairs = n.div_ceil(2);
            let mut a_src = src;
            let mut a_dst = dst;
            let mut a_n = n as i32;
            let mut args = [
                (&raw mut a_src).cast(),
                (&raw mut a_dst).cast(),
                (&raw mut a_n).cast(),
            ];
            self.launch_kernel(
                self.fns.f32_to_f16_kernel,
                (pairs.div_ceil(256), 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_f16_gemm(
            &self,
            stream: *mut c_void,
            w: &CudaBuf,
            bias_ptr: u64,
            d_x: u64,
            d_y: u64,
            m: u32,
            n: u32,
            k: u32,
            flags: i32,
            f16_out: bool,
        ) -> Result<(), String> {
            let (func, tile_m) = if f16_out {
                (self.fns.gemm_f16_tc_f16out, 64u32)
            } else if m <= 1500 {
                (self.fns.gemm_f16_tc_32x64, 32u32)
            } else {
                (self.fns.gemm_f16_tc, 64u32)
            };
            let mut a_x = d_x;
            let mut a_w = w.ptr();
            let mut a_y = d_y;
            let mut a_b = bias_ptr;
            let mut a_m = m as i32;
            let mut a_n = n as i32;
            let mut a_k = k as i32;
            let mut a_f = flags;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_y).cast(),
                (&raw mut a_b).cast(),
                (&raw mut a_m).cast(),
                (&raw mut a_n).cast(),
                (&raw mut a_k).cast(),
                (&raw mut a_f).cast(),
            ];
            self.launch_kernel(
                func,
                (n.div_ceil(64), m.div_ceil(tile_m), 1),
                (128, 1, 1),
                stream,
                &mut args,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_prequant_gemm_inner(
            &self,
            stream: *mut c_void,
            layer: &CudaLayer,
            d_xq: u64,
            d_xs: u64,
            d_y: u64,
            m: u32,
            extra_flags: i32,
            f16_out: bool,
        ) -> Result<(), String> {
            let n = layer.n;
            let k = layer.k;
            let mut flags = extra_flags;
            if layer.bias.is_some() {
                flags |= FLAG_BIAS;
            }
            let bias_ptr = layer.bias.as_ref().map_or(self.dummy_bias, |b| b.ptr());

            let (func, tile_m, tile_n, w_ptr, ws_ptr) = match &layer.kind {
                CudaKind::F16(_) => {
                    return Err("launch_prequant_gemm called on F16 layer".into());
                }
                CudaKind::Int8 {
                    codes,
                    scales,
                    group_shift,
                } => {
                    let sm75 = (self.sm_count * 3) / 4;
                    let (f, tm, tn) = if *group_shift == 7 {
                        if f16_out {
                            (self.fns.gemm_int8_tc_g128_f16out, 64u32, 64u32)
                        } else if m > 64 && n.div_ceil(64) * m.div_ceil(128) >= self.sm_count {
                            (self.fns.gemm_int8_tc_g128_128x64, 128u32, 64u32)
                        } else if m > 32 && n.div_ceil(64) * m.div_ceil(64) >= self.sm_count {
                            (self.fns.gemm_int8_tc_g128, 64u32, 64u32)
                        } else if m <= 1500 {
                            (self.fns.gemm_int8_tc_g128_32x64, 32u32, 64u32)
                        } else {
                            (self.fns.gemm_int8_tc_g128, 64u32, 64u32)
                        }
                    } else if m >= 512 && n >= 2048 {
                        if f16_out {
                            (self.fns.gemm_int8_tc_g32_128x128_f16out, 128u32, 128u32)
                        } else {
                            (self.fns.gemm_int8_tc_g32_128x128, 128u32, 128u32)
                        }
                    } else if m >= 512 && n >= 512 {
                        if f16_out {
                            (self.fns.gemm_int8_tc_g32_64x128_f16out, 64u32, 128u32)
                        } else {
                            (self.fns.gemm_int8_tc_g32_64x128, 64u32, 128u32)
                        }
                    } else if m <= 512 {
                        if f16_out {
                            (self.fns.gemm_int8_tc_g32_f16out_32x64, 32u32, 64u32)
                        } else if m > 64 && n.div_ceil(128) * m.div_ceil(128) >= self.sm_count {
                            (self.fns.gemm_int8_tc_g32_128x128, 128u32, 128u32)
                        } else if m > 64 && n.div_ceil(64) * m.div_ceil(128) >= self.sm_count {
                            (self.fns.gemm_int8_tc_g32_128x64, 128u32, 64u32)
                        } else if m > 32 && n.div_ceil(64) * m.div_ceil(64) >= self.sm_count {
                            (self.fns.gemm_int8_tc_g32, 64u32, 64u32)
                        } else if m > 32 && n.div_ceil(32) * m.div_ceil(64) >= sm75 {
                            (self.fns.gemm_int8_tc_g32_64x32, 64u32, 32u32)
                        } else if n.div_ceil(64) * m.div_ceil(32) < self.sm_count {
                            (self.fns.gemm_int8_tc_g32_32x32, 32u32, 32u32)
                        } else {
                            (self.fns.gemm_int8_tc_g32_32x64, 32u32, 64u32)
                        }
                    } else if f16_out {
                        (self.fns.gemm_int8_tc_g32_f16out, 64u32, 64u32)
                    } else {
                        (self.fns.gemm_int8_tc_g32, 64u32, 64u32)
                    };
                    (f, tm, tn, codes.ptr(), scales.ptr())
                }
                CudaKind::Ternary { codes, scales } => {
                    if f16_out {
                        return Err("gemm_ternary_tc has no direct f16_out kernel".into());
                    }
                    let (f, tm) = if m <= 1500 {
                        (self.fns.gemm_ternary_tc_32x64, 32u32)
                    } else {
                        (self.fns.gemm_ternary_tc, 64u32)
                    };
                    (f, tm, 64u32, codes.ptr(), scales.ptr())
                }
            };

            let mut a_xq = d_xq;
            let mut a_xs = d_xs;
            let mut a_w = w_ptr;
            let mut a_ws = ws_ptr;
            let mut a_y = d_y;
            let mut a_b = bias_ptr;
            let mut a_m = m as i32;
            let mut a_n = n as i32;
            let mut a_k = k as i32;
            let mut a_f = flags;
            let mut args = [
                (&raw mut a_xq).cast(),
                (&raw mut a_xs).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_ws).cast(),
                (&raw mut a_y).cast(),
                (&raw mut a_b).cast(),
                (&raw mut a_m).cast(),
                (&raw mut a_n).cast(),
                (&raw mut a_k).cast(),
                (&raw mut a_f).cast(),
            ];
            self.launch_kernel(
                func,
                (n.div_ceil(tile_n), m.div_ceil(tile_m), 1),
                (2 * tile_n, 1, 1),
                stream,
                &mut args,
            )
        }

        /// Runs GEMM for an `Int8` or `Ternary` layer using pre-quantized `(d_xq, d_xs)`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_prequant_gemm(
            &self,
            stream: *mut c_void,
            layer: &CudaLayer,
            d_xq: u64,
            d_xs: u64,
            d_y: u64,
            m: u32,
            extra_flags: i32,
        ) -> Result<(), String> {
            self.launch_prequant_gemm_inner(stream, layer, d_xq, d_xs, d_y, m, extra_flags, false)
        }

        /// Runs GEMM for an `Int8` layer using pre-quantized `(d_xq, d_xs)`, writing packed `f16` output.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_prequant_gemm_f16out(
            &self,
            stream: *mut c_void,
            layer: &CudaLayer,
            d_xq: u64,
            d_xs: u64,
            d_y_f16: u64,
            m: u32,
            extra_flags: i32,
        ) -> Result<(), String> {
            self.launch_prequant_gemm_inner(
                stream,
                layer,
                d_xq,
                d_xs,
                d_y_f16,
                m,
                extra_flags,
                true,
            )
        }

        /// Quantizes `d_x` (`[m, k] f32`) into `d_xq` (`i8`) and `d_xs` (`f32`) when needed,
        /// then runs the GEMM for `layer` into `d_y` (`[m, n] f32`).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn encode_layer_gemm(
            &self,
            stream: *mut c_void,
            layer: &CudaLayer,
            d_x: u64,
            d_xq: u64,
            d_xs: u64,
            d_y: u64,
            m: u32,
            extra_flags: i32,
        ) -> Result<(), String> {
            if let CudaKind::F16(w) = &layer.kind {
                let mut flags = extra_flags;
                if layer.bias.is_some() {
                    flags |= FLAG_BIAS;
                }
                let bias_ptr = layer.bias.as_ref().map_or(self.dummy_bias, |b| b.ptr());
                return self.launch_f16_gemm(
                    stream, w, bias_ptr, d_x, d_y, m, layer.n, layer.k, flags, false,
                );
            }
            let gshift = layer
                .group_shift()
                .expect("quantized layer has group_shift");
            self.launch_quantize_i8(stream, d_x, d_xq, d_xs, m, layer.k, gshift, false)?;
            self.launch_prequant_gemm_inner(stream, layer, d_xq, d_xs, d_y, m, extra_flags, false)
        }

        /// Runs `layer` GEMM writing `[m, n]` packed `f16` bits into `d_y_f16`.
        /// For `Ternary` layers, computes into `d_tmp_f32` (`[m, n] f32`) then converts.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn encode_layer_gemm_f16out(
            &self,
            stream: *mut c_void,
            layer: &CudaLayer,
            d_x: u64,
            d_xq: u64,
            d_xs: u64,
            d_y_f16: u64,
            d_tmp_f32: u64,
            m: u32,
            extra_flags: i32,
        ) -> Result<(), String> {
            match &layer.kind {
                CudaKind::F16(w) => {
                    let mut flags = extra_flags;
                    if layer.bias.is_some() {
                        flags |= FLAG_BIAS;
                    }
                    let bias_ptr = layer.bias.as_ref().map_or(self.dummy_bias, |b| b.ptr());
                    self.launch_f16_gemm(
                        stream, w, bias_ptr, d_x, d_y_f16, m, layer.n, layer.k, flags, true,
                    )
                }
                CudaKind::Int8 { group_shift, .. } => {
                    self.launch_quantize_i8(
                        stream,
                        d_x,
                        d_xq,
                        d_xs,
                        m,
                        layer.k,
                        *group_shift,
                        false,
                    )?;
                    self.launch_prequant_gemm_inner(
                        stream,
                        layer,
                        d_xq,
                        d_xs,
                        d_y_f16,
                        m,
                        extra_flags,
                        true,
                    )
                }
                CudaKind::Ternary { .. } => {
                    self.launch_quantize_i8(stream, d_x, d_xq, d_xs, m, layer.k, 7, false)?;
                    self.launch_prequant_gemm_inner(
                        stream,
                        layer,
                        d_xq,
                        d_xs,
                        d_tmp_f32,
                        m,
                        extra_flags,
                        false,
                    )?;
                    let elems = m
                        .checked_mul(layer.n)
                        .ok_or_else(|| "f16 conversion elements overflow".to_string())?;
                    self.launch_f32_to_f16(stream, d_tmp_f32, d_y_f16, elems)
                }
            }
        }

        /// Runs `layer` GEMM on already-quantized `(d_xq, d_xs)` writing `[m, n]` f32.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn encode_prequant_gemm(
            &self,
            stream: *mut c_void,
            layer: &CudaLayer,
            d_xq: u64,
            d_xs: u64,
            d_y: u64,
            m: u32,
            extra_flags: i32,
        ) -> Result<(), String> {
            self.launch_prequant_gemm_inner(stream, layer, d_xq, d_xs, d_y, m, extra_flags, false)
        }

        /// Runs `layer` GEMM on already-quantized `(d_xq, d_xs)` writing `[m, n]` packed `f16` bits.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn encode_prequant_gemm_f16out(
            &self,
            stream: *mut c_void,
            layer: &CudaLayer,
            d_xq: u64,
            d_xs: u64,
            d_y_f16: u64,
            d_tmp_f32: u64,
            m: u32,
            extra_flags: i32,
        ) -> Result<(), String> {
            match &layer.kind {
                CudaKind::Int8 { .. } => self.launch_prequant_gemm_inner(
                    stream,
                    layer,
                    d_xq,
                    d_xs,
                    d_y_f16,
                    m,
                    extra_flags,
                    true,
                ),
                CudaKind::Ternary { .. } => {
                    self.launch_prequant_gemm_inner(
                        stream,
                        layer,
                        d_xq,
                        d_xs,
                        d_tmp_f32,
                        m,
                        extra_flags,
                        false,
                    )?;
                    let elems = m
                        .checked_mul(layer.n)
                        .ok_or_else(|| "f16 conversion elements overflow".to_string())?;
                    self.launch_f32_to_f16(stream, d_tmp_f32, d_y_f16, elems)
                }
                CudaKind::F16(_) => Err("encode_prequant_gemm_f16out called on F16 layer".into()),
            }
        }

        fn trim(&self) {
            self.work.lock().clear();
        }
    }

    /// Resident matrix weights on CUDA (`F16`, `Int8`, or `Ternary`).
    #[derive(Clone, Debug)]
    pub(crate) struct CudaLayer {
        pub(crate) kind: CudaKind,
        pub(crate) n: u32,
        pub(crate) k: u32,
        pub(crate) bias: Option<Arc<CudaBuf>>,
    }

    #[derive(Clone, Debug)]
    pub(crate) enum CudaKind {
        F16(Arc<CudaBuf>),
        Int8 {
            codes: Arc<CudaBuf>,
            scales: Arc<CudaBuf>,
            group_shift: u32,
        },
        Ternary {
            codes: Arc<CudaBuf>,
            scales: Arc<CudaBuf>,
        },
    }

    fn dim(value: usize) -> Result<u32, String> {
        u32::try_from(value).map_err(|_| format!("layer dimension {value} does not fit in u32"))
    }

    fn check_len(kind: &str, n: usize, k: usize, len: usize) -> Result<(), String> {
        if n.checked_mul(k) == Some(len) {
            Ok(())
        } else {
            Err(format!("{kind} cuda layer {n}x{k} has {len} weights"))
        }
    }

    // Adjacent CUDA lanes read adjacent output channels within a group.
    fn upload_scales(
        gpu: &CudaGpu,
        scales: &[f32],
        n: usize,
        groups: usize,
    ) -> Result<Arc<CudaBuf>, String> {
        let mut transposed = vec![0.0; scales.len()];
        for row in 0..n {
            for g in 0..groups {
                transposed[g * n + row] = scales[row * groups + g];
            }
        }
        gpu.upload_weight_bytes(bytemuck::cast_slice(&transposed))
    }

    fn upload_bias(
        gpu: &CudaGpu,
        n: usize,
        bias: Option<&[f32]>,
    ) -> Result<Option<Arc<CudaBuf>>, String> {
        match bias {
            Some(bias) if !bias.is_empty() => {
                if bias.len() != n {
                    return Err(format!("cuda layer bias length {} != {n}", bias.len()));
                }
                let bytes: &[u8] = bytemuck::cast_slice(bias);
                gpu.upload_weight_bytes(bytes).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// Host-side staged weight payload for direct streaming CUDA uploads without
    /// packing CPU `Dense`/`Int8` matrices or touching the `.trit/` disk cache.
    pub(crate) enum HostCudaMat {
        Q8 {
            n: usize,
            k: usize,
            group: usize,
            codes: Vec<i8>,
            scales: Vec<f32>,
            bias: Option<Vec<f32>>,
        },
        F16 {
            n: usize,
            k: usize,
            bits: Vec<u16>,
            bias: Option<Vec<f32>>,
        },
    }

    impl HostCudaMat {
        pub(crate) fn load(
            t: &crate::cpu::tensors::Tensors,
            parts: &[(&str, usize)],
            k: usize,
        ) -> Result<Self, String> {
            use crate::cpu::gemm::{Dense, Precision};
            use crate::cpu::int8::Q8_0_BLOCK;
            use crate::cpu::kernels::GROUP;
            if parts.is_empty() {
                return Err("cuda layer has no parts".into());
            }
            let out_features: usize = parts.iter().map(|(_, rows)| *rows).sum();
            let len = out_features
                .checked_mul(k)
                .ok_or_else(|| format!("cuda layer {out_features}x{k}: size overflow"))?;
            if parts
                .iter()
                .any(|(name, _)| t.is_native_q4_0(&format!("{name}.weight")))
            {
                return Err("Q4_0 direct CUDA load uses standard loader".into());
            }
            let mut bias = Vec::with_capacity(out_features);
            let mut any_bias = false;
            for &(name, rows) in parts {
                let bname = format!("{name}.bias");
                if t.has(&bname) {
                    bias.extend(t.f32_len(&bname, rows)?);
                    any_bias = true;
                } else {
                    bias.extend(std::iter::repeat_n(0.0, rows));
                }
            }
            let bias = any_bias.then_some(bias);
            if parts
                .iter()
                .all(|(name, _)| t.is_native_bf16(&format!("{name}.weight")))
            {
                let mut bits = Vec::with_capacity(len);
                for &(name, rows) in parts {
                    bits.extend(t.f16_bits(&format!("{name}.weight"), rows * k)?);
                }
                return Ok(Self::F16 {
                    n: out_features,
                    k,
                    bits,
                    bias,
                });
            }
            let precision = t.precision_of(&format!("{}.weight", parts[0].0));
            if precision == Precision::Q8_0 && k.is_multiple_of(Q8_0_BLOCK) {
                let mut codes = Vec::with_capacity(len);
                let mut scales = Vec::with_capacity(len / Q8_0_BLOCK);
                for &(name, rows) in parts {
                    t.read_q8_0_into(
                        &format!("{name}.weight"),
                        rows * k,
                        &mut codes,
                        None,
                        Some(&mut scales),
                    )?;
                }
                return Ok(Self::Q8 {
                    n: out_features,
                    k,
                    group: Q8_0_BLOCK,
                    codes,
                    scales,
                    bias,
                });
            }
            let quant_group = if Dense::uses_int8(out_features, k, precision) {
                Some(GROUP)
            } else if precision == Precision::Int8 && k.is_multiple_of(Q8_0_BLOCK) {
                Some(Q8_0_BLOCK)
            } else {
                None
            };
            if let Some(group) = quant_group {
                let groups = k / group;
                let mut codes = vec![0i8; len];
                let mut scales = vec![0.0f32; out_features * groups];
                let mut row_off = 0usize;
                for &(name, rows) in parts {
                    t.quantize_int8_into(
                        &format!("{name}.weight"),
                        rows,
                        k,
                        group,
                        &mut codes[row_off * k..(row_off + rows) * k],
                        &mut scales[row_off * groups..(row_off + rows) * groups],
                    )?;
                    row_off += rows;
                }
                return Ok(Self::Q8 {
                    n: out_features,
                    k,
                    group,
                    codes,
                    scales,
                    bias,
                });
            }
            let mut bits = Vec::with_capacity(len);
            for &(name, rows) in parts {
                bits.extend(t.f16_bits(&format!("{name}.weight"), rows * k)?);
            }
            Ok(Self::F16 {
                n: out_features,
                k,
                bits,
                bias,
            })
        }

        pub(crate) fn upload(self) -> Result<CudaLayer, String> {
            match self {
                Self::Q8 {
                    n,
                    k,
                    group,
                    codes,
                    scales,
                    bias,
                } => CudaLayer::int8_bytes(n, k, group, &codes, &scales, bias.as_deref()),
                Self::F16 { n, k, bits, bias } => CudaLayer::f16_bits(n, k, &bits, bias.as_deref()),
            }
        }
    }

    impl CudaLayer {
        pub(crate) fn load_from_tensors(
            t: &crate::cpu::tensors::Tensors,
            parts: &[(&str, usize)],
            k: usize,
        ) -> Result<Self, String> {
            HostCudaMat::load(t, parts, k)?.upload()
        }

        pub(crate) fn f32(
            n: usize,
            k: usize,
            weight: &[f32],
            bias: Option<&[f32]>,
        ) -> Result<Self, String> {
            check_len("f32", n, k, weight.len())?;
            let gpu = CudaGpu::get()?;
            let bits: Vec<u16> = weight.iter().copied().map(f32_to_f16).collect();
            let buf = gpu.upload_weight_bytes(bytemuck::cast_slice(&bits))?;
            Ok(Self {
                kind: CudaKind::F16(buf),
                n: dim(n)?,
                k: dim(k)?,
                bias: upload_bias(gpu, n, bias)?,
            })
        }

        pub(crate) fn f16_bits(
            n: usize,
            k: usize,
            bits: &[u16],
            bias: Option<&[f32]>,
        ) -> Result<Self, String> {
            check_len("f16", n, k, bits.len())?;
            let gpu = CudaGpu::get()?;
            let buf = gpu.upload_weight_bytes(bytemuck::cast_slice(bits))?;
            Ok(Self {
                kind: CudaKind::F16(buf),
                n: dim(n)?,
                k: dim(k)?,
                bias: upload_bias(gpu, n, bias)?,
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
            check_len("int8", n, k, codes.len())?;
            Self::int8_inner(n, k, group, bytemuck::cast_slice(codes), scales, bias)
        }

        pub(crate) fn int8_words(
            n: usize,
            k: usize,
            group: usize,
            words: &[u32],
            scales: &[f32],
            bias: Option<&[f32]>,
        ) -> Result<Self, String> {
            let expected_words = k
                .checked_div(4)
                .and_then(|k4| n.checked_mul(k4))
                .ok_or_else(|| format!("int8 cuda layer {n}x{k} overflows"))?;
            if !k.is_multiple_of(4) || words.len() != expected_words {
                return Err(format!(
                    "int8 cuda layer {n}x{k} has {} packed words, expected {expected_words}",
                    words.len()
                ));
            }
            Self::int8_inner(n, k, group, bytemuck::cast_slice(words), scales, bias)
        }

        fn int8_inner(
            n: usize,
            k: usize,
            group: usize,
            code_bytes: &[u8],
            scales: &[f32],
            bias: Option<&[f32]>,
        ) -> Result<Self, String> {
            let group_shift = match group {
                32 => 5u32,
                128 => 7u32,
                _ => return Err(format!("int8 cuda layer unsupported group size {group}")),
            };
            let gpu = CudaGpu::get()?;
            let groups = k / group;
            let expected_scales = n
                .checked_mul(groups)
                .ok_or_else(|| format!("int8 cuda layer {n}x{k} scales overflow"))?;
            if !k.is_multiple_of(32) || !k.is_multiple_of(group) || scales.len() != expected_scales
            {
                return Err(format!(
                    "int8 cuda layer {n}x{k} (group {group}) does not match its pack"
                ));
            }
            Ok(Self {
                kind: CudaKind::Int8 {
                    codes: gpu.upload_weight_bytes(code_bytes)?,
                    scales: upload_scales(gpu, scales, n, groups)?,
                    group_shift,
                },
                n: dim(n)?,
                k: dim(k)?,
                bias: upload_bias(gpu, n, bias)?,
            })
        }

        pub(crate) fn ternary(
            n: usize,
            k: usize,
            codes: &[u32],
            scales: &[f32],
            bias: Option<&[f32]>,
        ) -> Result<Self, String> {
            let gpu = CudaGpu::get()?;
            let words = k / 16;
            let groups = k / 128;
            if !k.is_multiple_of(128)
                || n.checked_mul(words) != Some(codes.len())
                || n.checked_mul(groups) != Some(scales.len())
            {
                return Err(format!(
                    "ternary cuda layer {n}x{k} does not match its pack"
                ));
            }
            Ok(Self {
                kind: CudaKind::Ternary {
                    codes: gpu.upload_weight_bytes(bytemuck::cast_slice(codes))?,
                    scales: upload_scales(gpu, scales, n, groups)?,
                },
                n: dim(n)?,
                k: dim(k)?,
                bias: upload_bias(gpu, n, bias)?,
            })
        }

        pub(crate) fn rows(&self) -> u32 {
            self.n
        }

        pub(crate) fn cols(&self) -> u32 {
            self.k
        }

        pub(crate) fn group_shift(&self) -> Option<u32> {
            match &self.kind {
                CudaKind::F16(_) => None,
                CudaKind::Int8 { group_shift, .. } => Some(*group_shift),
                CudaKind::Ternary { .. } => Some(7),
            }
        }

        pub(crate) fn forward(&self, x: &[f32], rows: usize, relu: bool) -> Result<Buf, String> {
            let gpu = CudaGpu::get()?;
            gpu.check_alive()?;
            let m = u32::try_from(rows).map_err(|_| format!("gemm has {rows} rows"))?;
            let (n, k) = (self.n, self.k);
            if m == 0 || n == 0 {
                return Ok(Buf::scratch(0));
            }
            let cells = rows
                .checked_mul(k as usize)
                .ok_or_else(|| format!("gemm input {rows}x{k} overflows"))?;
            if x.len() < cells {
                return Err(format!("gemm input has {} values, needs {cells}", x.len()));
            }
            let y_cells = rows
                .checked_mul(n as usize)
                .ok_or_else(|| format!("gemm output {rows}x{n} overflows"))?;
            let x_bytes = cells
                .checked_mul(4)
                .ok_or_else(|| "gemm input bytes overflow".to_string())?;
            let y_bytes = y_cells
                .checked_mul(4)
                .ok_or_else(|| "gemm output bytes overflow".to_string())?;
            let (xq_bytes, xs_bytes) = quant_scratch_bytes(&self.kind, rows, k as usize)?;

            gpu.set_current()?;
            let mut work = gpu.work.lock();
            let stream = work.stream.raw();
            let wait_ev = work.wait_ev.raw();
            let d_x = gpu.ensure_dev(&mut work.d_x, x_bytes)?;
            let d_y = gpu.ensure_dev(&mut work.d_y, y_bytes)?;
            let d_xq = if xq_bytes > 0 {
                gpu.ensure_dev(&mut work.d_xq, xq_bytes)?
            } else {
                0
            };
            let d_xs = if xs_bytes > 0 {
                gpu.ensure_dev(&mut work.d_xs, xs_bytes)?
            } else {
                0
            };

            let in_ptr = {
                let in_pin = gpu.ensure_pinned(&mut work.in_pin, x_bytes)?;
                in_pin
                    .as_mut_bytes(x_bytes)
                    .copy_from_slice(bytemuck::cast_slice(&x[..cells]));
                in_pin.as_ptr()
            };
            gpu.upload_htod_async(d_x, in_ptr, x_bytes, stream)?;

            let extra = if relu { FLAG_RELU } else { 0 };
            gpu.encode_layer_gemm(stream, self, d_x, d_xq, d_xs, d_y, m, extra)?;

            let out_ptr = gpu.ensure_pinned(&mut work.out_pin, y_bytes)?.as_mut_ptr();
            gpu.download_dtoh_async(out_ptr, d_y, y_bytes, stream)?;
            gpu.wait_stream(stream, wait_ev, "cuda gemm")?;

            let mut out = Buf::scratch(y_cells);
            out.copy_from_slice(
                work.out_pin
                    .as_ref()
                    .expect("allocated")
                    .as_f32_slice(y_cells),
            );
            Ok(out)
        }

        pub(crate) fn forward_gelu_pair(
            &self,
            second: &Self,
            x: &[f32],
            rows: usize,
        ) -> Result<Buf, String> {
            let gpu = CudaGpu::get()?;
            gpu.check_alive()?;
            let m = u32::try_from(rows).map_err(|_| format!("ffn has {rows} rows"))?;
            if self.n != second.k {
                return Err(format!(
                    "ffn width mismatch: first outputs {}, second expects {}",
                    self.n, second.k
                ));
            }
            let (k1, mid, n2) = (self.k, self.n, second.n);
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
            let y_cells = rows
                .checked_mul(n2 as usize)
                .ok_or_else(|| format!("ffn output {rows}x{n2} overflows"))?;
            let x_bytes = x_cells
                .checked_mul(4)
                .ok_or_else(|| "ffn input bytes overflow".to_string())?;
            let mid_bytes = mid_cells
                .checked_mul(4)
                .ok_or_else(|| "ffn hidden bytes overflow".to_string())?;
            let y_bytes = y_cells
                .checked_mul(4)
                .ok_or_else(|| "ffn output bytes overflow".to_string())?;
            let (xq1, xs1) = quant_scratch_bytes(&self.kind, rows, k1 as usize)?;
            let (xq2, xs2) = quant_scratch_bytes(&second.kind, rows, mid as usize)?;
            let xq_bytes = xq1.max(xq2);
            let xs_bytes = xs1.max(xs2);

            gpu.set_current()?;
            let mut work = gpu.work.lock();
            let stream = work.stream.raw();
            let wait_ev = work.wait_ev.raw();
            let d_x = gpu.ensure_dev(&mut work.d_x, x_bytes)?;
            let d_mid = gpu.ensure_dev(&mut work.d_mid, mid_bytes)?;
            let d_y = gpu.ensure_dev(&mut work.d_y, y_bytes)?;
            let d_xq = if xq_bytes > 0 {
                gpu.ensure_dev(&mut work.d_xq, xq_bytes)?
            } else {
                0
            };
            let d_xs = if xs_bytes > 0 {
                gpu.ensure_dev(&mut work.d_xs, xs_bytes)?
            } else {
                0
            };

            let in_ptr = {
                let in_pin = gpu.ensure_pinned(&mut work.in_pin, x_bytes)?;
                in_pin
                    .as_mut_bytes(x_bytes)
                    .copy_from_slice(bytemuck::cast_slice(&x[..x_cells]));
                in_pin.as_ptr()
            };
            gpu.upload_htod_async(d_x, in_ptr, x_bytes, stream)?;

            if let Some(gshift) = second.group_shift() {
                gpu.encode_layer_gemm(stream, self, d_x, d_xq, d_xs, d_mid, m, 0)?;
                gpu.launch_gelu_quant_i8(stream, d_mid, d_xq, d_xs, m, mid, gshift)?;
                gpu.launch_prequant_gemm(stream, second, d_xq, d_xs, d_y, m, 0)?;
            } else {
                gpu.encode_layer_gemm(stream, self, d_x, d_xq, d_xs, d_mid, m, FLAG_GELU)?;
                gpu.encode_layer_gemm(stream, second, d_mid, d_xq, d_xs, d_y, m, 0)?;
            }

            let out_ptr = gpu.ensure_pinned(&mut work.out_pin, y_bytes)?.as_mut_ptr();
            gpu.download_dtoh_async(out_ptr, d_y, y_bytes, stream)?;
            gpu.wait_stream(stream, wait_ev, "cuda gelu pair")?;

            let mut out = Buf::scratch(y_cells);
            out.copy_from_slice(
                work.out_pin
                    .as_ref()
                    .expect("allocated")
                    .as_f32_slice(y_cells),
            );
            Ok(out)
        }
    }

    fn quant_scratch_bytes(
        kind: &CudaKind,
        rows: usize,
        k: usize,
    ) -> Result<(usize, usize), String> {
        let gshift = match kind {
            CudaKind::F16(_) => return Ok((0, 0)),
            CudaKind::Int8 { group_shift, .. } => *group_shift as usize,
            CudaKind::Ternary { .. } => 7usize,
        };
        let xq_bytes = rows
            .checked_mul(k)
            .ok_or_else(|| "cuda xq bytes overflow".to_string())?;
        let xs_bytes = rows
            .checked_mul(k >> gshift)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "cuda xs bytes overflow".to_string())?;
        Ok((xq_bytes, xs_bytes))
    }

    pub(crate) fn trim_if_init() {
        if let Some(Ok(gpu)) = CUDA_GPU.get() {
            gpu.trim();
        }
    }

    pub(crate) fn weight_bytes() -> u64 {
        WEIGHT_BYTES.load(Ordering::Relaxed)
    }
}

#[cfg(not(all(
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
)))]
mod imp {
    use super::*;

    #[derive(Debug)]
    pub(crate) struct CudaGpu;
    #[derive(Clone, Debug)]
    pub(crate) struct CudaLayer;

    impl CudaGpu {
        pub(crate) fn get() -> Result<&'static CudaGpu, String> {
            Err("CUDA unavailable on this target".into())
        }

        pub(crate) fn path(&self) -> &str {
            ""
        }
    }

    impl CudaLayer {
        pub(crate) fn f32(
            _: usize,
            _: usize,
            _: &[f32],
            _: Option<&[f32]>,
        ) -> Result<Self, String> {
            Err("CUDA unavailable on this target".into())
        }
        pub(crate) fn f16_bits(
            _: usize,
            _: usize,
            _: &[u16],
            _: Option<&[f32]>,
        ) -> Result<Self, String> {
            Err("CUDA unavailable on this target".into())
        }
        pub(crate) fn int8_bytes(
            _: usize,
            _: usize,
            _: usize,
            _: &[i8],
            _: &[f32],
            _: Option<&[f32]>,
        ) -> Result<Self, String> {
            Err("CUDA unavailable on this target".into())
        }
        pub(crate) fn int8_words(
            _: usize,
            _: usize,
            _: usize,
            _: &[u32],
            _: &[f32],
            _: Option<&[f32]>,
        ) -> Result<Self, String> {
            Err("CUDA unavailable on this target".into())
        }
        pub(crate) fn ternary(
            _: usize,
            _: usize,
            _: &[u32],
            _: &[f32],
            _: Option<&[f32]>,
        ) -> Result<Self, String> {
            Err("CUDA unavailable on this target".into())
        }
        pub(crate) fn rows(&self) -> u32 {
            0
        }
        pub(crate) fn cols(&self) -> u32 {
            0
        }
        pub(crate) fn group_shift(&self) -> Option<u32> {
            None
        }
        pub(crate) fn forward(&self, _: &[f32], _: usize, _: bool) -> Result<Buf, String> {
            Err("CUDA unavailable on this target".into())
        }
        pub(crate) fn forward_gelu_pair(
            &self,
            _: &Self,
            _: &[f32],
            _: usize,
        ) -> Result<Buf, String> {
            Err("CUDA unavailable on this target".into())
        }
    }

    pub(crate) fn trim_if_init() {}
    pub(crate) fn weight_bytes() -> u64 {
        0
    }
}

pub(crate) use imp::*;

pub(crate) fn profile_enabled() -> bool {
    matches!(std::env::var("TRIT_GPU_PROFILE").as_deref(), Ok("1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    #[test]
    fn cuda_group_scales_match_partial_tiles() {
        if CudaGpu::get().is_err() {
            return;
        }
        let n = 67;
        for (group, groups) in [(32, 3), (128, 2)] {
            let k = group * groups;
            let scales: Vec<_> = (0..n * groups).map(|i| (i % 17 + 1) as f32).collect();
            let layer = CudaLayer::int8_bytes(n, k, group, &vec![1; n * k], &scales, None).unwrap();
            for m in [63, 64, 71, 200, 512, 513, 1500, 1501] {
                // Constant within each group makes quantization exact.
                let x: Vec<_> = (0..m * k)
                    .map(|i| 127.0 * ((i / group) % 11 + 1) as f32)
                    .collect();
                let y = layer.forward(&x, m, false).unwrap();
                for (i, &actual) in y.iter().enumerate() {
                    let expected: f32 = (0..groups)
                        .map(|g| {
                            x[i / n * k + g * group] * scales[i % n * groups + g] * group as f32
                        })
                        .sum();
                    assert_eq!(actual, expected, "group {group} m {m} index {i}");
                }
            }
        }
    }

    #[cfg(all(
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    #[test]
    fn gemm_int8_tc_g32_128x128() {
        if CudaGpu::get().is_err() {
            return;
        }
        for (m, n, k) in [(1153usize, 517usize, 96usize), (577, 2053, 96)] {
            let w: Vec<i8> = (0..n * k).map(|i| (i * 73) as i8).collect();
            let scales: Vec<_> = (0..n * 3).map(|i| (i % 13 + 1) as f32 * 0.0003).collect();
            let layer = CudaLayer::int8_bytes(n, k, 32, &w, &scales, None).unwrap();
            let x: Vec<_> = (0..m * k)
                .map(|i| ((i / 32) % 11 + 1) as f32 * 0.037)
                .collect();
            let y = layer.forward(&x, m, false).unwrap();
            for (i, &v) in y.iter().enumerate() {
                let (r, c) = (i / n, i % n);
                let expected: f32 = (0..k)
                    .map(|j| x[r * k + j] * w[c * k + j] as f32 * scales[c * 3 + j / 32])
                    .sum();
                assert!(
                    (v - expected).abs() < 1e-3,
                    "shape {m}x{n}x{k} index {i}: {v} vs {expected}"
                );
            }
        }
    }

    #[cfg(all(
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    #[test]
    fn cuda_gelu_quant_i8_pair_matches_reference() {
        if CudaGpu::get().is_err() {
            return;
        }
        let (m, k1, mid, n2) = (37usize, 64usize, 128usize, 48usize);
        let w1: Vec<i8> = (0..mid * k1).map(|i| ((i * 37) % 19) as i8 - 9).collect();
        let s1: Vec<f32> = (0..mid * (k1 / 32))
            .map(|i| (i % 7 + 1) as f32 * 0.01)
            .collect();
        let b1: Vec<f32> = (0..mid).map(|i| (i % 5) as f32 * 0.05 - 0.1).collect();
        let w2: Vec<i8> = (0..n2 * mid).map(|i| ((i * 29) % 17) as i8 - 8).collect();
        let s2: Vec<f32> = (0..n2 * (mid / 32))
            .map(|i| (i % 9 + 1) as f32 * 0.01)
            .collect();
        let b2: Vec<f32> = (0..n2).map(|i| (i % 7) as f32 * 0.03 - 0.05).collect();
        let x: Vec<f32> = (0..m * k1)
            .map(|i| ((i * 13) % 23) as f32 * 0.07 - 0.8)
            .collect();
        let l1 = CudaLayer::int8_bytes(mid, k1, 32, &w1, &s1, Some(&b1)).unwrap();
        let l2 = CudaLayer::int8_bytes(n2, mid, 32, &w2, &s2, Some(&b2)).unwrap();
        let fused = l1.forward_gelu_pair(&l2, &x, m).unwrap();
        let mut h = l1.forward(&x, m, false).unwrap();
        crate::cpu::activation::gelu(&mut h);
        let ref_y = l2.forward(&h, m, false).unwrap();
        for (i, (&a, &b)) in fused.iter().zip(ref_y.iter()).enumerate() {
            assert!((a - b).abs() < 1e-2, "index {i}: fused={a} ref={b}");
        }
    }

    #[test]
    fn cuda_layer_gemm_and_gelu_match_cpu() {
        let Ok(_) = CudaGpu::get() else {
            return;
        };
        let (m, n, k) = (67usize, 97usize, 128usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17) % 29) as f32 * 0.05 - 0.7)
            .collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 13) % 23) as f32 * 0.04 - 0.45)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect();

        let layer = CudaLayer::f32(n, k, &w, Some(&bias)).expect("cuda layer");
        let y = layer.forward(&x, m, true).expect("cuda forward");
        for row in 0..m {
            for col in 0..n {
                let mut acc = bias[col];
                for j in 0..k {
                    let xf = crate::cpu::tensors::f16_to_f32(f32_to_f16(x[row * k + j]));
                    let wf = crate::cpu::tensors::f16_to_f32(f32_to_f16(w[col * k + j]));
                    acc += xf * wf;
                }
                let expected = acc.max(0.0);
                let got = y[row * n + col];
                assert!(
                    (got - expected).abs() < 2e-2,
                    "row {row} col {col}: got {got}, expected {expected}"
                );
            }
        }
    }
}
