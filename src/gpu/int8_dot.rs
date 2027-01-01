//! Products of int8 weights with int8 activations on Vulkan, for encoders that
//! keep their activations on the GPU.

use super::encoder::{Mat, MatKind};
use super::ops::{storage, Op, Part};
use super::wgpu_imp::WgpuGpu;

pub(crate) struct Ops {
    quantize: Op,
    gemm: Tile,
    /// A product with few tiles has more workgroups with this one, and more of
    /// the GPU works: 11 to 21 % less time for Parakeet and Cohere 2B.
    small: Tile,
    ternary: Option<Tile>,
}

/// `gemm_int8.wgsl` with tiles of `side` rows and columns.
#[derive(Clone)]
pub(super) struct Tile {
    op: Op,
    side: u32,
}

impl Tile {
    pub(super) fn source(side: u32) -> String {
        include_str!("shaders/gemm_int8.wgsl")
            .replace("TILE_SIDE", &side.to_string())
            .replace("PER_LANE", &(side / 8).to_string())
    }
}

/// Whether int8 dot products are an instruction of the adapter. Vulkan 1.3 has
/// them on every device, but a driver can make them of many instructions, and
/// then the f32 product is faster. On DirectX 12, `dot4add_i8packed` is a
/// required instruction of Shader Model 6.4; Trit ships precompiled signed
/// SM 6.4 DXIL so no `dxcompiler.dll` is needed on the user's computer.
pub(super) fn accelerated(adapter: &wgpu::Adapter, dx12_sm64: bool) -> bool {
    vulkan_accelerated(adapter) || dx12_sm64
}

fn vulkan_accelerated(adapter: &wgpu::Adapter) -> bool {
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

// Compile separate weight readers so the inner loop has no format branch.
fn adreno_source(ternary: bool) -> String {
    let (weight, shift, read) = if ternary {
        (
            "u32",
            "7u",
            r#"// Spread the four two-bit digits of each byte into four bytes.
    let x = (vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
    let y = (x | (x << vec4<u32>(12u))) & vec4<u32>(0x000f000fu);
    let z = (y | (y << vec4<u32>(6u))) & vec4<u32>(0x03030303u);
    // Set the high bits to prevent borrows between bytes when subtracting one.
    return ((z | vec4<u32>(0x80808080u)) - vec4<u32>(0x01010101u)) ^ vec4<u32>(0x80808080u);"#,
        )
    } else {
        ("vec4<u32>", "(p.flags >> 2u) & 15u", "return word;")
    };
    include_str!("shaders/adreno_gemm.wgsl")
        .replace("WEIGHT", weight)
        .replace("SHIFT", shift)
        .replace("READ_CODE", read)
}

impl Ops {
    fn adreno(gpu: &WgpuGpu) -> Result<Self, String> {
        let quantize = Op::new(
            gpu,
            "rww",
            include_str!("shaders/adreno_quantize.wgsl"),
            "quantize_int8",
        )?;
        let tile = |ternary| -> Result<Tile, String> {
            let op = Op::new(gpu, "rrrrwr", &adreno_source(ternary), "gemm_int8")?;
            Ok(Tile { op, side: 32 })
        };
        let gemm = tile(false)?;
        Ok(Self {
            quantize,
            small: gemm.clone(),
            gemm,
            ternary: Some(tile(true)?),
        })
    }

    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        if gpu.adreno_750 {
            return Self::adreno(gpu);
        }
        let quantize = include_str!("shaders/quantize_int8.wgsl");
        let (g64, g32) = (Tile::source(64), Tile::source(32));
        let mut ops = Op::new_many(
            gpu,
            &[
                ("rww", quantize, "quantize_int8"),
                ("rrrrwr", &g64, "gemm_int8"),
                ("rrrrwr", &g32, "gemm_int8"),
            ],
        )?;
        let small = ops.pop().unwrap();
        let gemm = ops.pop().unwrap();
        let quantize = ops.pop().unwrap();
        Ok(Self {
            quantize,
            ternary: None,
            gemm: Tile { op: gemm, side: 64 },
            small: Tile {
                op: small,
                side: 32,
            },
        })
    }

    /// Whether `mat` has the weights that these shaders read.
    pub(crate) fn takes(&self, mat: &Mat) -> bool {
        if mat.kind() == MatKind::Ternary {
            return self.ternary.is_some() && mat.k().is_multiple_of(128);
        }
        let shift = mat.flags() >> 2 & 15;
        mat.kind() == MatKind::Int8
            && mat.scales().is_some()
            && matches!(shift, 5 | 7)
            && mat.k().is_multiple_of(if shift == 7 { 128 } else { 64 })
    }
}

/// The quantized activations of the product that runs.
pub(crate) struct Input {
    codes: wgpu::Buffer,
    scales: wgpu::Buffer,
}

impl Input {
    /// Room for `values` activations.
    pub(crate) fn new(device: &wgpu::Device, values: usize) -> Result<Self, String> {
        Ok(Self {
            codes: storage(device, "trit-int8-x", values)?,
            scales: storage(device, "trit-int8-x-scales", values.div_ceil(32) * 4)?,
        })
    }
}

pub(crate) struct Product {
    /// Present when this product quantizes `x`; `None` reuses the previous `Input`.
    quantize: Option<wgpu::BindGroup>,
    /// Activation scale groups in one row (`k >> 5`, always 32-value groups).
    scales: u32,
    gemm: wgpu::BindGroup,
    columns: u32,
    ternary: bool,
}

impl Product {
    /// `y = x * mat`. The slot `at` holds `[rows, n, k, flags]` when it runs.
    /// Without `quantize`, the product before it had the same `x` and groups.
    pub(super) fn new(
        gpu: &WgpuGpu,
        ops: &Ops,
        mat: &Mat,
        input: &Input,
        (x, y): (Part<'_>, Part<'_>),
        at: (&wgpu::Buffer, usize),
        quantize: bool,
    ) -> Self {
        let none = gpu.dummy();
        let buffers = [
            Part::from(&input.codes),
            Part::from(&input.scales),
            Part::from(mat.weight()),
            Part::from(mat.scales().unwrap_or(none)),
            y,
            Part::from(mat.bias().unwrap_or(none)),
        ];
        Self {
            quantize: quantize.then(|| {
                let buffers = [x, (&input.codes).into(), (&input.scales).into()];
                ops.quantize.bind(gpu, buffers, at)
            }),
            scales: mat.k() >> 5,
            gemm: ops.gemm.op.bind(gpu, buffers, at),
            columns: mat.n(),
            ternary: mat.kind() == MatKind::Ternary,
        }
    }

    /// Whether both the quantize and gemm dispatches for `rows` fit in `limit`.
    pub(crate) fn fits(&self, rows: u32, limit: u32) -> bool {
        let side = 32;
        self.columns.div_ceil(side).max(rows.div_ceil(side)) <= limit
            && rows
                .checked_mul(self.scales)
                .is_some_and(|groups| groups.div_ceil(16) <= limit)
    }

    pub(crate) fn dispatch(&self, ops: &Ops, pass: &mut wgpu::ComputePass<'_>, rows: u32) {
        let tiles = |tile: &Tile| self.columns.div_ceil(tile.side) * rows.div_ceil(tile.side);
        let small = tiles(&ops.gemm) < 256;
        self.quantize(ops, pass, rows);
        let tile = if self.ternary {
            ops.ternary
                .as_ref()
                .expect("Ops::takes checked ternary support")
        } else if small {
            &ops.small
        } else {
            &ops.gemm
        };
        self.multiply(tile, pass, rows);
    }

    fn quantize(&self, ops: &Ops, pass: &mut wgpu::ComputePass<'_>, rows: u32) {
        if let Some(group) = &self.quantize {
            let groups = (rows * self.scales).div_ceil(16);
            ops.quantize.run(pass, group, (groups, 1));
        }
    }

    fn multiply(&self, tile: &Tile, pass: &mut wgpu::ComputePass<'_>, rows: u32) {
        let groups = (self.columns.div_ceil(tile.side), rows.div_ceil(tile.side));
        tile.op.run(pass, &self.gemm, groups);
    }
}

#[cfg(test)]
mod tests {
    use super::super::ops::{readback, Params};
    use super::super::{read_buf, test_lock, Gpu, Layer, Upload, FLAG_RELU};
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
        check_products(gpu, ops, false);
    }

    #[test]
    fn adreno_products_match_the_cpu() {
        let _guard = test_lock();
        let Ok(gpu) = Gpu::get() else { return };
        if gpu.is_cuda() || gpu.wgpu().is_dx12() {
            return;
        }
        let gpu = gpu.wgpu();
        let ops = Ops::adreno(gpu).unwrap();
        check_products(gpu, &ops, false);
        check_products(gpu, &ops, true);
    }

    fn check_products(gpu: &WgpuGpu, ops: &Ops, ternary: bool) {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / 8_388_608.0 - 1.0
        };
        for (group, n, k) in [
            (32usize, 1usize, 64usize),
            (32, 33, 64),
            (32, 100, 64),
            (32, 576, 192),
            (32, 384, 192),
            (32, 192, 384),
            (128, 100, 256),
            (128, 65, 128),
        ] {
            if ternary && group != 128 {
                continue;
            }
            let most = 130;
            let x: Vec<f32> = (0..most * k).map(|_| 2.0 * next()).collect();
            let codes: Vec<i8> = (0..n * k)
                .map(|_| {
                    if ternary {
                        (next() * 1.49).round() as i8
                    } else {
                        (127.0 * next()) as i8
                    }
                })
                .collect();
            let scales: Vec<f32> = (0..n * k / group)
                .map(|_| 0.01 * next().abs() + 1e-4)
                .collect();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();
            let layer = if ternary {
                let packed: Vec<u32> = codes
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|chunk| {
                        chunk
                            .iter()
                            .rev()
                            .fold(0, |word, &digit| word << 2 | (digit + 1) as u32)
                    })
                    .collect();
                Layer::ternary(n, k, &packed, &scales, Some(&bias)).unwrap()
            } else {
                Layer::int8_bytes(n, k, group, &codes, &scales, Some(&bias), Upload::AtLoad)
                    .unwrap()
            };
            let mat = Mat::from_layer(&layer);
            assert!(ops.takes(&mat));
            let device = gpu.device();
            let input = gpu
                .upload("trit-int8-test-x", bytemuck::cast_slice(&x))
                .unwrap();
            // Keep a guard for up to 63 extra rows and 63 extra columns.
            let poison = vec![f32::NAN; (most + 64) * n + 64];
            let size = std::mem::size_of_val(poison.as_slice());
            let out = storage(device, "trit-int8-test", size).unwrap();
            let size = size as u64;
            let mut params = Params::new(gpu, 1).unwrap();
            let quantized = Input::new(device, most * k).unwrap();
            let (from, to) = (
                (Part::from(&input), Part::from(&out)),
                (&params.buffer.clone(), 0),
            );
            let product = Product::new(gpu, ops, &mat, &quantized, from, to, true);
            let cases = [most, 1, 31, 32, 33, 37, 63, 64, 65].map(|rows| (rows, false));
            for (rows, relu) in cases.into_iter().chain([(33, true)]) {
                let flags = mat.flags() | (u32::from(relu) * FLAG_RELU);
                params.set(0, [rows as u32, n as u32, k as u32, flags]);
                params.write(gpu.queue());
                let activation = if ternary { 128 } else { 32 };
                let q = Quantized::grouped(
                    Isa::Scalar,
                    &x[..rows * k],
                    rows,
                    k,
                    activation,
                    group == 32,
                );
                let (q, x_groups, w_groups) = (q.as_ref(), k / activation, k / group);
                let tiles = if ternary {
                    [ops.ternary.as_ref().unwrap(); 2]
                } else {
                    [&ops.small, &ops.gemm]
                };
                let [got, got64] = tiles.map(|tile| {
                    // Never let a previous tile hide a missing store.
                    gpu.queue()
                        .write_buffer(&out, 0, bytemuck::cast_slice(&poison));
                    let mut encoder = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        product.quantize(ops, &mut pass, rows as u32);
                        product.multiply(tile, &mut pass, rows as u32);
                    }
                    let read = readback(device, size);
                    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
                    gpu.flush_uploads();
                    gpu.queue().submit([encoder.finish()]);
                    let result = read_buf(&read, size, poison.len()).unwrap();
                    assert!(
                        result[rows * n..].iter().all(|v| v.is_nan()),
                        "{}x{} tile wrote past {rows} rows of {n} columns",
                        tile.side,
                        tile.side
                    );
                    result
                });
                for (at, (&got, &got64)) in got[..rows * n].iter().zip(got64.iter()).enumerate() {
                    let (r, c) = (at / n, at % n);
                    let mut want = bias[c];
                    for g in 0..x_groups {
                        let wg = (g * activation) / group;
                        let dot: i32 = (g * activation..(g + 1) * activation)
                            .map(|i| i32::from(q.values[r * k + i]) * i32::from(codes[c * k + i]))
                            .sum();
                        want += dot as f32 * q.scales[r * x_groups + g] * scales[c * w_groups + wg];
                    }
                    if relu {
                        want = want.max(0.0);
                    }
                    // A GPU can divide with an error, so a value between two
                    // codes can get the other one: up to 0.02 of the output.
                    assert!(
                        (got - want).abs() < 0.04,
                        "group {group}, {rows} of {n}x{k}, row {r} column {c}: {got} and {want}"
                    );
                    assert!(
                        (got64 - want).abs() < 0.04,
                        "64x64 group {group}, {rows} of {n}x{k}, row {r} column {c}: {got64} and {want}"
                    );
                }
            }
        }
    }
}
