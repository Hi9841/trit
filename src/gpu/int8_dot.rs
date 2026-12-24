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
}

/// `gemm_int8.wgsl` with tiles of `side` rows and columns.
struct Tile {
    op: Op,
    side: u32,
}

impl Tile {
    fn new(gpu: &WgpuGpu, side: u32) -> Result<Self, String> {
        let lanes = format!("{}u", side / 4);
        let source = include_str!("shaders/gemm_int8.wgsl").replace("SIDE", &lanes);
        let op = Op::new(gpu, "rrrrwr", &source, "gemm_int8")?;
        Ok(Self { op, side })
    }
}

/// Whether int8 dot products are an instruction of the adapter. Vulkan 1.3 has
/// them on every device, but a driver can make them of many instructions, and
/// then the f32 product is faster. On DirectX 12, `dot4add_i8packed` is a
/// required instruction of Shader Model 6.4 (DXC 1.4+ and SM 6.4+ hardware);
/// FXC only targets SM 5.1 so it is disabled there.
pub(super) fn accelerated(adapter: &wgpu::Adapter, device: &wgpu::Device) -> bool {
    if vulkan_accelerated(adapter) {
        return true;
    }
    #[cfg(windows)]
    if dx12_accelerated(adapter, device) {
        return true;
    }
    let _ = device;
    false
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

#[cfg(windows)]
fn dx12_accelerated(adapter: &wgpu::Adapter, device: &wgpu::Device) -> bool {
    use windows::core::{w, Interface, GUID, HRESULT};
    use windows::Win32::Graphics::Direct3D::Dxc;
    use windows::Win32::Graphics::Direct3D12;
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

    if adapter.get_info().backend != wgpu::Backend::Dx12 {
        return false;
    }
    // FXC caps wgpu's DX12 shader model at 5.1, where `SHADER_INT64` and `SHADER_F16`
    // are both unavailable. Require at least one so we know wgpu selected DXC.
    let features = adapter.features();
    if !features.intersects(wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_F16) {
        return false;
    }
    // Confirm the DXC DLL loaded by wgpu supports at least Shader Model 6.4 (DXC 1.4+).
    // SAFETY: `GetModuleHandleW` does not increment the refcount and only checks whether
    // `dxcompiler.dll` is already loaded in this process.
    let module = unsafe { GetModuleHandleW(w!("dxcompiler.dll")) };
    let Ok(module) = module else {
        return false;
    };
    type DxcCreateInstanceFn = unsafe extern "system" fn(
        rclsid: *const GUID,
        riid: *const GUID,
        ppv: *mut *mut core::ffi::c_void,
    ) -> HRESULT;
    // SAFETY: `module` is valid for the lifetime of the DX12 wgpu instance; we query
    // the standard `DxcCreateInstance` export and check its version via COM.
    let dxc_ok = unsafe {
        let Some(sym) = GetProcAddress(module, windows::core::s!("DxcCreateInstance")) else {
            return false;
        };
        let create: DxcCreateInstanceFn = std::mem::transmute(sym);
        let mut compiler: Option<Dxc::IDxcCompiler3> = None;
        if create(
            &Dxc::CLSID_DxcCompiler,
            &Dxc::IDxcCompiler3::IID,
            <*mut _>::cast(&mut compiler),
        )
        .is_err()
        {
            return false;
        }
        let Some(compiler) = compiler else {
            return false;
        };
        let Ok(info) = compiler.cast::<Dxc::IDxcVersionInfo>() else {
            return false;
        };
        let (mut major, mut minor) = (0u32, 0u32);
        if info.GetVersion(&mut major, &mut minor).is_err() {
            return false;
        }
        major > 1 || (major == 1 && minor >= 4)
    };
    if !dxc_ok {
        return false;
    }
    // Confirm the D3D12 device supports Shader Model 6.4, where `dot4add_i8packed` is required.
    // SAFETY: nothing here destroys or modifies the HAL device.
    let Some(hal_dev) = (unsafe { device.as_hal::<wgpu::hal::api::Dx12>() }) else {
        return false;
    };
    let mut sm = Direct3D12::D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: Direct3D12::D3D_SHADER_MODEL_6_4,
    };
    // SAFETY: `sm` matches `D3D12_FEATURE_SHADER_MODEL`.
    let hr = unsafe {
        hal_dev.raw_device().CheckFeatureSupport(
            Direct3D12::D3D12_FEATURE_SHADER_MODEL,
            <*mut _>::cast(&mut sm),
            std::mem::size_of_val(&sm) as u32,
        )
    };
    hr.is_ok() && sm.HighestShaderModel.0 >= Direct3D12::D3D_SHADER_MODEL_6_4.0
}

impl Ops {
    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        let quantize = include_str!("shaders/quantize_int8.wgsl");
        Ok(Self {
            quantize: Op::new(gpu, "rww", quantize, "quantize_int8")?,
            gemm: Tile::new(gpu, 64)?,
            small: Tile::new(gpu, 32)?,
        })
    }

    /// Whether `mat` has the weights that these shaders read.
    pub(crate) fn takes(&self, mat: &Mat) -> bool {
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
        self.multiply(if small { &ops.small } else { &ops.gemm }, pass, rows);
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
            let input = gpu
                .upload("trit-int8-test-x", bytemuck::cast_slice(&x))
                .unwrap();
            let out = storage(device, "trit-int8-test", 4 * most * n).unwrap();
            let mut params = Params::new(gpu, 1).unwrap();
            let quantized = Input::new(device, most * k).unwrap();
            let (from, to) = (
                (Part::from(&input), Part::from(&out)),
                (&params.buffer.clone(), 0),
            );
            let product = Product::new(gpu, ops, &mat, &quantized, from, to, true);
            for rows in [most, 1, 37, 64, 65] {
                params.set(0, [rows as u32, n as u32, k as u32, mat.flags()]);
                params.write(gpu.queue());
                let size = 4 * (rows * n) as u64;
                let q = Quantized::grouped(Isa::Scalar, &x[..rows * k], rows, k, 32, group == 32);
                let (q, x_groups, w_groups) = (q.as_ref(), k / 32, k / group);
                let [got, got64] = [&ops.small, &ops.gemm].map(|tile| {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        product.quantize(ops, &mut pass, rows as u32);
                        product.multiply(tile, &mut pass, rows as u32);
                    }
                    let read = readback(device, size);
                    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
                    gpu.queue().submit([encoder.finish()]);
                    read_buf(&read, size, rows * n).unwrap()
                });
                for (at, (&got, &got64)) in got.iter().zip(got64.iter()).enumerate() {
                    let (r, c) = (at / n, at % n);
                    let mut want = bias[c];
                    for g in 0..x_groups {
                        let wg = (g * 32) / group;
                        let dot: i32 = (g * 32..(g + 1) * 32)
                            .map(|i| i32::from(q.values[r * k + i]) * i32::from(codes[c * k + i]))
                            .sum();
                        want += dot as f32 * q.scales[r * x_groups + g] * scales[c * w_groups + wg];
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
