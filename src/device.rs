//! Where the products run, and the one place that knows if a GPU exists.

/// Where the dense, int8, and ternary products run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// Every product runs on the CPU. The default outside GPU-enabled ARM64 Android builds.
    Cpu,
    /// Dense, int8, and ternary products run on the GPU. Fails if there is
    /// no hardware GPU adapter (software adapters are rejected) or if built
    /// with `--no-default-features`.
    Gpu,
    /// GPU when a hardware adapter has a resident GPU path faster than CPU for
    /// this family (Parakeet on any hardware GPU, Whisper on CUDA, Cohere 2 on
    /// CUDA/Metal); CPU otherwise.
    Auto,
}

impl Default for Device {
    fn default() -> Self {
        if cfg!(all(
            target_os = "android",
            target_arch = "aarch64",
            feature = "gpu"
        )) {
            Self::Auto
        } else {
            Self::Cpu
        }
    }
}

impl Device {
    pub const NAMES: [&str; 3] = ["cpu", "gpu", "auto"];

    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "device `{other}`: use one of {}",
                Self::NAMES.join(", ")
            )),
        }
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// Which GPU backends have a verified resident execution path faster than CPU
/// for a model family, governing `Device::Auto` selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AutoGpu {
    /// No resident GPU path that beats CPU on `Device::Auto`.
    Never,
    /// Resident encoder/decoder on any hardware GPU backend (CUDA, Metal, wgpu).
    AnyHardware,
    /// Resident encoder + decoder on native CUDA (`sm_80+`).
    CudaOnly,
    /// Resident end-to-end engine on native CUDA (`sm_80+`) or Apple Metal.
    CudaOrMetal,
}

#[cfg(feature = "gpu")]
fn android_auto(_gpu: &crate::gpu::Gpu) -> bool {
    #[cfg(target_os = "android")]
    return _gpu.shader_f16() || _gpu.adreno_750();
    #[cfg(not(target_os = "android"))]
    true
}

pub(crate) fn auto_gpu_matches(policy: AutoGpu) -> bool {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = policy;
        false
    }
    #[cfg(feature = "gpu")]
    {
        match policy {
            AutoGpu::Never => false,
            // Android also has a packed dot-product path for the Adreno 750.
            // Explicit Device::Gpu still allows Vulkan without shaderFloat16.
            AutoGpu::AnyHardware => crate::gpu::Gpu::get().is_ok_and(android_auto),
            AutoGpu::CudaOnly => crate::gpu::is_cuda_active(),
            AutoGpu::CudaOrMetal => {
                #[cfg(target_vendor = "apple")]
                {
                    crate::gpu::metal::enabled() && gpu_adapter().is_ok()
                }
                #[cfg(not(target_vendor = "apple"))]
                {
                    crate::gpu::is_cuda_active()
                }
            }
        }
    }
}

/// `TRIT_DEVICE=cpu|gpu|auto` overrides the requested device at load.
/// `Cpu` runs on the CPU. `Gpu` fails when there is no hardware GPU adapter
/// (software adapters are rejected) or when Trit was built without `gpu`.
/// `Auto` uses the GPU only when the active backend has a resident path faster
/// than the CPU (`auto_gpu`), and the CPU otherwise. Returns `Cpu` or `Gpu`.
///
/// Why `Auto` gates by backend: per-op GPU matmuls transfer activations to the
/// GPU and back every layer, which is slower than the CPU on discrete GPUs.
/// Resident engines (Parakeet on CUDA/Metal/wgpu, Whisper on CUDA, Cohere 2 on
/// CUDA/Metal) keep activations on-device end-to-end and beat the CPU by 4-30x.
pub(crate) fn active_device(requested: Device, auto_gpu: AutoGpu) -> Result<Device, String> {
    match wanted(requested)? {
        Device::Cpu => Ok(Device::Cpu),
        Device::Gpu => gpu_adapter().map(|_| Device::Gpu),
        Device::Auto => Ok(if auto_gpu_matches(auto_gpu) {
            Device::Gpu
        } else {
            Device::Cpu
        }),
    }
}

/// The device that a load asks for: that of `TRIT_DEVICE`, or `requested`.
fn wanted(requested: Device) -> Result<Device, String> {
    match std::env::var("TRIT_DEVICE") {
        Ok(name) if !name.is_empty() => Device::parse(&name.to_ascii_lowercase()),
        _ => Ok(requested),
    }
}

/// Whether a load asks for the GPU, or takes one when it is faster.
pub(crate) fn may_use_gpu(requested: Device) -> bool {
    wanted(requested).is_ok_and(|device| device != Device::Cpu)
}

/// The GPU adapter, for example `NVIDIA GeForce RTX 4090, Dx12, f16`, or the
/// reason there is none.
#[cfg(feature = "gpu")]
pub fn gpu_adapter() -> Result<String, String> {
    crate::gpu::Gpu::get().map(|gpu| gpu.path().to_string())
}

/// The GPU adapter, or the reason there is none.
#[cfg(not(feature = "gpu"))]
pub fn gpu_adapter() -> Result<String, String> {
    Err("trit was built without the gpu feature".into())
}

/// `gpu_adapter` as text: the adapter or the reason.
pub fn gpu_path() -> String {
    gpu_adapter().unwrap_or_else(|reason| reason)
}

/// Bytes of weight buffers resident on the GPU. 0 before a GPU load.
pub fn gpu_weight_bytes() -> u64 {
    #[cfg(feature = "gpu")]
    {
        crate::gpu::weight_bytes()
    }
    #[cfg(not(feature = "gpu"))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_device_follows_the_platform() {
        #[cfg(all(target_os = "android", target_arch = "aarch64", feature = "gpu"))]
        assert_eq!(Device::default(), Device::Auto);
        #[cfg(not(all(target_os = "android", target_arch = "aarch64", feature = "gpu")))]
        assert_eq!(Device::default(), Device::Cpu);
    }

    #[test]
    fn parse_device_names() {
        assert_eq!(Device::parse("cpu"), Ok(Device::Cpu));
        assert_eq!(Device::parse("gpu"), Ok(Device::Gpu));
        assert_eq!(Device::parse("auto"), Ok(Device::Auto));
        assert!(Device::parse("tpu").is_err());
    }

    #[test]
    fn auto_gpu_policy_is_consistent() {
        assert!(!auto_gpu_matches(AutoGpu::Never));
        #[cfg(not(feature = "gpu"))]
        {
            assert!(!auto_gpu_matches(AutoGpu::AnyHardware));
            assert!(!auto_gpu_matches(AutoGpu::CudaOnly));
            assert!(!auto_gpu_matches(AutoGpu::CudaOrMetal));
        }
        #[cfg(feature = "gpu")]
        {
            let has_hw = gpu_adapter().is_ok();
            let eligible = has_hw && android_auto(crate::gpu::Gpu::get().unwrap());
            assert_eq!(auto_gpu_matches(AutoGpu::AnyHardware), eligible);
            if !has_hw {
                assert!(!auto_gpu_matches(AutoGpu::CudaOnly));
                assert!(!auto_gpu_matches(AutoGpu::CudaOrMetal));
            }
            if crate::gpu::is_cuda_active() {
                assert!(auto_gpu_matches(AutoGpu::CudaOnly));
                assert!(auto_gpu_matches(AutoGpu::CudaOrMetal));
            }
        }
    }
}
