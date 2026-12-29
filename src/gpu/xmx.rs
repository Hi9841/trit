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
            || adapter.limits().max_compute_workgroup_storage_size < 27648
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
        let check = canary(gpu, &int8, Some(ops.matrix_layout())).and_then(|()| {
            if let Some(pipe) = &half {
                canary(gpu, pipe, None)?;
            }
            Ok(())
        });
        if let Err(error) = check {
            crate::log(&format!(
                "Arc XMX self-test failed, using standard kernels: {error}"
            ));
            return None;
        }
        crate::log(&format!("Arc XMX encoder active ({mode:?})"));
        Some(Self { int8, half })
    }
}

/// Exercise one full tile before trusting the driver's fragment layout. Each
/// group of 32 contributes a unique, nonzero integer for every output cell.
fn canary(
    gpu: &WgpuGpu,
    pipe: &wgpu::ComputePipeline,
    int8: Option<&wgpu::BindGroupLayout>,
) -> Result<(), String> {
    use super::ops::{bind, readback, storage, Params};
    let (m, n, k) = if int8.is_some() {
        (128, 64, 128)
    } else {
        (64, 64, 1024)
    };
    let mut x = vec![0i8; m * k];
    let mut w = vec![0i8; n * k];
    for (r, row) in x.chunks_exact_mut(k).enumerate() {
        for group in row.as_chunks_mut::<32>().0 {
            group[0] = (r as i32 - m as i32) as i8;
            group[1] = -1;
        }
    }
    for (c, row) in w.chunks_exact_mut(k).enumerate() {
        for group in row.as_chunks_mut::<32>().0 {
            group[0] = -64;
            group[1] = -(c as i8) - 1;
        }
    }
    let device = gpu.device();
    let queue = gpu.queue();
    let upload = |data: &[u8]| {
        let buffer = storage(device, "trit-xmx-test", data.len())?;
        queue.write_buffer(&buffer, 0, data);
        Ok::<_, String>(buffer)
    };
    let bytes = 4 * m * n;
    let output = storage(device, "trit-xmx-output", bytes)?;
    let read = readback(device, bytes as u64);
    let mut params = Params::new(gpu, 1)?;
    params.set(0, [m as u32, n as u32, k as u32, 5 << 2]);
    params.write(queue);
    let at = (&params.buffer, 0);
    let bias = gpu.dummy();
    let group = if let Some(layout) = int8 {
        let x = upload(bytemuck::cast_slice(&x))?;
        let w = upload(bytemuck::cast_slice(&w))?;
        let scales = upload(bytemuck::cast_slice(&vec![1.0f32; m * k / 32]))?;
        bind(gpu, layout, [&x, &scales, &w, &scales, &output, bias], at)
    } else {
        let x: Vec<_> = x.into_iter().map(f32::from).collect();
        let w: Vec<_> = w
            .into_iter()
            .map(|v| crate::cpu::tensors::f32_to_f16(f32::from(v)))
            .collect();
        let x = upload(bytemuck::cast_slice(&x))?;
        let w = upload(bytemuck::cast_slice(&w))?;
        bind(gpu, gpu.gemm_layout(), [&x, &w, &output, bias], at)
    };
    let mut commands = device.create_command_encoder(&Default::default());
    commands.clear_buffer(&output, 0, None);
    {
        let mut pass = commands.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    commands.copy_buffer_to_buffer(&output, 0, &read, 0, bytes as u64);
    queue.submit([commands.finish()]);
    let values = super::wgpu_imp::read_buf(&read, bytes as u64, m * n)?;
    for (i, &value) in values.iter().enumerate() {
        let expected = ((m - i / n) * n + i % n + 1) * (k / 32);
        if value != expected as f32 {
            return Err(format!("K={k} cell {i}: expected {expected}, got {value}"));
        }
    }
    Ok(())
}
