//! Opt-in Arc cooperative matrices for the 1024-wide Parakeet encoder.
//! Fragment layout is driver-specific. Restrict passthrough to the exact
//! Windows adapter and driver tested, including its 32-lane subgroup size.
//! The mixed path rounds the inputs to two convolution projections to f16.
use super::{encoder::Cfg, int8_dot, pop_scopes, push_scopes, wgpu_imp::WgpuGpu};

pub(super) const FEATURES: wgpu::Features = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX
    .union(wgpu::Features::PASSTHROUGH_SHADERS)
    .union(wgpu::Features::SHADER_F16);

#[derive(Clone, Copy, Debug)]
pub(super) enum Mode {
    Int8,
    Mixed,
}

impl Mode {
    pub(super) fn requested(adapter: &wgpu::Adapter, info: &wgpu::AdapterInfo) -> Option<Self> {
        let mode = match std::env::var("TRIT_ARC_XMX").as_deref() {
            Ok("int8") => Self::Int8,
            Ok("mixed") => Self::Mixed,
            _ => return None,
        };
        if !cfg!(windows)
            || info.backend != wgpu::Backend::Vulkan
            || (info.vendor, info.device) != (0x8086, 0xe222)
            || info.driver_info != "101.9261"
            || !adapter.features().contains(FEATURES)
            || adapter.limits().max_compute_workgroup_storage_size < 16384
            || !supported_subgroup(adapter)
        {
            crate::log("Arc XMX unavailable on this adapter or driver, using standard kernels");
            return None;
        }
        Some(mode)
    }
}

fn supported_subgroup(adapter: &wgpu::Adapter) -> bool {
    use ash::vk;
    // SAFETY: the borrowed adapter keeps the instance and physical device alive.
    let Some(adapter) = (unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return false;
    };
    let instance = adapter.shared_instance();
    if instance.instance_api_version() < vk::API_VERSION_1_3 {
        return false;
    }
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
    // SAFETY: properties and its chained structure are valid for this query.
    unsafe {
        instance
            .raw_instance()
            .get_physical_device_properties2(adapter.raw_physical_device(), &mut properties);
    }
    subgroup.subgroup_size == 32
}

pub(super) struct Matrices {
    pub int8: wgpu::ComputePipeline,
    pub half: Option<wgpu::ComputePipeline>,
}

impl Matrices {
    pub(super) fn build(gpu: &WgpuGpu, ops: Option<&int8_dot::Ops>, cfg: &Cfg) -> Option<Self> {
        let mode = gpu.xmx?;
        let ops = ops?;
        if cfg.d != 1024 || cfg.f != 4096 {
            return None;
        }
        let device = gpu.device();
        let scopes = push_scopes(device);
        let int8 = super::wgpu_imp::xmx_pipeline(
            device,
            ops.matrix_layout(),
            include_bytes!("shaders/xmx/int8.spv"),
            "trit-arc-int8",
        );
        let half = matches!(mode, Mode::Mixed).then(|| {
            super::wgpu_imp::xmx_pipeline(
                device,
                gpu.gemm_layout(),
                include_bytes!("shaders/xmx/half.spv"),
                "trit-arc-half",
            )
        });
        if let Err(error) = pop_scopes(scopes) {
            crate::log(&format!(
                "Arc XMX pipeline failed, using standard kernels: {error}"
            ));
            return None;
        }
        crate::log(&format!("Arc XMX encoder active ({mode:?})"));
        Some(Self { int8, half })
    }
}
