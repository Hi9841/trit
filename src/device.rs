//! Where the products run, and the one place that knows if a GPU exists.

/// Where the dense, int8, and ternary products run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// Every product runs on the CPU. The default.
    #[default]
    Cpu,
    /// Dense, int8, and ternary products run on the GPU. Fails if there is
    /// no hardware GPU adapter (software adapters are rejected) or if built
    /// with `--no-default-features`.
    Gpu,
    /// GPU for Parakeet families when a hardware GPU adapter is present, CPU
    /// for other families or when no hardware GPU is present.
    Auto,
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

/// `TRIT_DEVICE=cpu|gpu|auto` overrides the requested device at load.
/// `Cpu` runs on the CPU. `Gpu` fails when there is no hardware GPU adapter
/// (software adapters are rejected) or when Trit was built without `gpu`.
/// `Auto` uses the GPU for Parakeet families (`gpu_gain`) when a hardware GPU
/// adapter is present, and the CPU otherwise. Returns `Cpu` or `Gpu`.
///
/// Why `Auto` keeps non-Parakeet families on the CPU by default: a single
/// dense product on other families transfers to the GPU and back per layer.
/// On an RTX 4090 that made Whisper tiny, base.en, and large-v3-turbo 1.7,
/// 2.0, and 2.6 times slower than the CPU (3 clips of 5 s, 2026-11-09); pass
/// `Device::Gpu` to opt into the resident GPU audio encoder on supported
/// adapters.
pub(crate) fn active_device(requested: Device, gpu_gain: bool) -> Result<Device, String> {
    let requested = match std::env::var("TRIT_DEVICE") {
        Ok(name) if !name.is_empty() => Device::parse(&name.to_ascii_lowercase())?,
        _ => requested,
    };
    match requested {
        Device::Cpu => Ok(Device::Cpu),
        Device::Gpu => gpu_adapter().map(|_| Device::Gpu),
        Device::Auto => Ok(if gpu_gain && gpu_adapter().is_ok() {
            Device::Gpu
        } else {
            Device::Cpu
        }),
    }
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
    fn default_device_is_cpu() {
        assert_eq!(Device::default(), Device::Cpu);
    }

    #[test]
    fn parse_device_names() {
        assert_eq!(Device::parse("cpu"), Ok(Device::Cpu));
        assert_eq!(Device::parse("gpu"), Ok(Device::Gpu));
        assert_eq!(Device::parse("auto"), Ok(Device::Auto));
        assert!(Device::parse("tpu").is_err());
    }
}
