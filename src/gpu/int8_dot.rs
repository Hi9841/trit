//! Products of int8 weights with int8 activations on Vulkan, for encoders that
//! keep their activations on the GPU.

use super::encoder::{layout, make_group, storage, uniform, Mat, MatKind, SlotKind};
use super::pipeline;
use super::wgpu_imp::WgpuGpu;

/// Rows and columns of one workgroup of `gemm_int8.wgsl`.
const TILE: u32 = 64;

type Op = (wgpu::BindGroupLayout, wgpu::ComputePipeline);

pub(crate) struct Ops {
    quantize: Op,
    gemm: Op,
}

/// Whether int8 dot products are an instruction of the adapter. Vulkan 1.3 has
/// them on every device, but a driver can make them of many instructions, and
/// then the f32 product is faster. DirectX 12 needs shader model 6.4 for them,
/// which the compiler of Windows does not have.
pub(super) fn accelerated(adapter: &wgpu::Adapter) -> bool {
    use ash::vk;
    // SAFETY: nothing here destroys or changes the adapter.
    let Some(adapter) = (unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return false;
    };
    let instance = adapter.shared_instance();
    if instance.instance_api_version() < vk::API_VERSION_1_1 {
        return false;
    }
    let mut dot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
    let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut dot);
    // SAFETY: the instance and its device live as long as `adapter`. A device
    // that does not know `dot` leaves it as it is: false.
    unsafe {
        instance
            .raw_instance()
            .get_physical_device_properties2(adapter.raw_physical_device(), &mut all);
    }
    dot.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE
}

impl Ops {
    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        use SlotKind::{Read as R, Uniform as U, Write as W};
        let op = |kinds: &[SlotKind], source: &str, entry: &str| -> Result<Op, String> {
            let layout = layout(gpu.device(), kinds, &format!("trit-{entry}"));
            let pipe = pipeline(gpu.device(), &layout, source, entry, entry)?;
            Ok((layout, pipe))
        };
        Ok(Self {
            quantize: op(
                &[R, W, W, U],
                include_str!("shaders/quantize_int8.wgsl"),
                "quantize_int8",
            )?,
            gemm: op(
                &[R, R, R, R, W, R, U],
                include_str!("shaders/gemm_int8.wgsl"),
                "gemm_int8",
            )?,
        })
    }

    /// Whether `mat` has the weights that these shaders read.
    pub(crate) fn takes(&self, mat: &Mat) -> bool {
        mat.kind() == MatKind::Int8
            && mat.scales().is_some()
            && mat
                .k()
                .is_multiple_of(if mat.flags() >> 2 & 15 == 7 { 128 } else { 64 })
    }
}

/// The quantized activations of the product that runs.
pub(crate) struct Input {
    codes: wgpu::Buffer,
    scales: wgpu::Buffer,
}

impl Input {
    /// Room for `values` activations.
    pub(crate) fn new(device: &wgpu::Device, values: u32) -> Self {
        let buffer = |label, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.next_multiple_of(16),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        Self {
            codes: buffer("trit-int8-x", u64::from(values)),
            scales: buffer("trit-int8-x-scales", u64::from(values) / 8),
        }
    }
}

pub(crate) struct Product {
    quantize: Option<(wgpu::BindGroup, u32)>,
    gemm: wgpu::BindGroup,
    groups: (u32, u32),
}

impl Product {
    /// `y = x * mat` for `rows` rows. `slot` of `params` holds `Quad { rows,
    /// n, k, flags }`. Without `quantize`, the product before it had the same
    /// `x` and the same groups.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        gpu: &WgpuGpu,
        ops: &Ops,
        mat: &Mat,
        input: &Input,
        rows: u32,
        (x, y): (&wgpu::Buffer, &wgpu::Buffer),
        (params, slot): (&wgpu::Buffer, usize),
        quantize: bool,
    ) -> Self {
        let device = gpu.device();
        let shift = mat.flags() >> 2 & 15;
        let group = make_group(
            device,
            &ops.quantize.0,
            "trit-quantize-int8",
            &[
                storage(0, x),
                storage(1, &input.codes),
                storage(2, &input.scales),
                uniform(3, params, slot),
            ],
        );
        Self {
            quantize: quantize.then(|| (group, (rows * (mat.k() >> shift)).div_ceil(256))),
            gemm: make_group(
                device,
                &ops.gemm.0,
                "trit-gemm-int8",
                &[
                    storage(0, &input.codes),
                    storage(1, &input.scales),
                    storage(2, mat.weight()),
                    storage(3, mat.scales().unwrap_or(gpu.dummy())),
                    storage(4, y),
                    storage(5, mat.bias().unwrap_or(gpu.dummy())),
                    uniform(6, params, slot),
                ],
            ),
            groups: (mat.n().div_ceil(TILE), rows.div_ceil(TILE)),
        }
    }

    pub(crate) fn dispatch(&self, ops: &Ops, pass: &mut wgpu::ComputePass<'_>) {
        if let Some((group, count)) = &self.quantize {
            pass.set_pipeline(&ops.quantize.1);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(*count, 1, 1);
        }
        pass.set_pipeline(&ops.gemm.1);
        pass.set_bind_group(0, &self.gemm, &[]);
        pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
    }
}
