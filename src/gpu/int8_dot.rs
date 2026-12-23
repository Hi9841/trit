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
    /// With the scale groups of one row.
    quantize: Option<(wgpu::BindGroup, u32)>,
    gemm: wgpu::BindGroup,
    groups_x: u32,
}

impl Product {
    /// `y = x * mat`. `slot` of `params` holds `Quad { rows, n, k, flags }`
    /// when it runs. Without `quantize`, the product before it had the same
    /// `x` and the same groups.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        gpu: &WgpuGpu,
        ops: &Ops,
        mat: &Mat,
        input: &Input,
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
            quantize: quantize.then(|| (group, mat.k() >> shift)),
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
            groups_x: mat.n().div_ceil(TILE),
        }
    }

    pub(crate) fn dispatch(&self, ops: &Ops, pass: &mut wgpu::ComputePass<'_>, rows: u32) {
        if let Some((group, scales)) = &self.quantize {
            pass.set_pipeline(&ops.quantize.1);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups((rows * scales).div_ceil(256), 1, 1);
        }
        pass.set_pipeline(&ops.gemm.1);
        pass.set_bind_group(0, &self.gemm, &[]);
        pass.dispatch_workgroups(self.groups_x, rows.div_ceil(TILE), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::super::encoder::{put, Quad, STRIDE};
    use super::super::{read_buf, test_lock, Gpu, Layer, Upload};
    use super::*;
    use crate::cpu::kernels::{Isa, Quantized};

    /// Shapes that end inside a tile, and rows that change from one run to the
    /// next, as the windows of Whisper do.
    #[test]
    fn products_match_the_cpu() {
        let _guard = test_lock();
        let Ok(gpu) = Gpu::get() else { return };
        if gpu.is_cuda() {
            return;
        }
        let gpu = gpu.wgpu();
        let Some(ops) = gpu.int8_dot_ops() else {
            return;
        };
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / 8_388_608.0 - 1.0
        };
        for (group, n, k) in [
            (32usize, 100usize, 64usize),
            (32, 576, 192),
            (32, 384, 192),
            (32, 192, 384),
            (128, 100, 256),
            (128, 65, 128),
        ] {
            let most = 130;
            let x: Vec<f32> = (0..most * k).map(|_| 2.0 * next()).collect();
            let codes: Vec<i8> = (0..n * k).map(|_| (127.0 * next()) as i8).collect();
            let scales: Vec<f32> = (0..n * k / group)
                .map(|_| 0.01 * next().abs() + 1e-4)
                .collect();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();
            let layer =
                Layer::int8_bytes(n, k, group, &codes, &scales, Some(&bias), Upload::AtLoad)
                    .unwrap();
            let mat = Mat::from_layer(&layer);
            assert!(ops.takes(&mat));
            let device = gpu.device();
            let buffer = |size: usize, usage| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("trit-int8-test"),
                    size: size as u64,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let input = gpu
                .upload("trit-int8-test-x", bytemuck::cast_slice(&x))
                .unwrap();
            let out = buffer(
                4 * most * n,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let params = buffer(
                STRIDE,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let quantized = Input::new(device, (most * k) as u32);
            let (from, to) = ((&input, &out), (&params, 0));
            let product = Product::new(gpu, ops, &mat, &quantized, from, to, true);
            for rows in [most, 1, 37, 64, 65] {
                let mut bytes = vec![0u8; STRIDE];
                let shape = Quad {
                    a: rows as u32,
                    b: n as u32,
                    c: k as u32,
                    d: mat.flags(),
                };
                put(&mut bytes, 0, &shape);
                gpu.queue().write_buffer(&params, 0, &bytes);
                let size = 4 * rows * n;
                let read = buffer(
                    size,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                );
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    product.dispatch(ops, &mut pass, rows as u32);
                }
                encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size as u64);
                gpu.queue().submit([encoder.finish()]);
                let got = read_buf(&read, size as u64, rows * n).unwrap();
                let q =
                    Quantized::grouped(Isa::Scalar, &x[..rows * k], rows, k, group, group == 32);
                let (q, groups) = (q.as_ref(), k / group);
                for (at, got) in got.iter().enumerate() {
                    let (r, c) = (at / n, at % n);
                    let mut want = bias[c];
                    for g in 0..groups {
                        let dot: i32 = (g * group..(g + 1) * group)
                            .map(|i| i32::from(q.values[r * k + i]) * i32::from(codes[c * k + i]))
                            .sum();
                        want += dot as f32 * q.scales[r * groups + g] * scales[c * groups + g];
                    }
                    // A GPU can divide with an error, so a value between two
                    // codes can get the other one: up to 0.02 of the output.
                    assert!(
                        (got - want).abs() < 0.04,
                        "group {group}, {rows} of {n}x{k}, row {r} column {c}: {got} and {want}"
                    );
                }
            }
        }
    }
}
