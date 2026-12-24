//! The matrix products of the resident engines on Vulkan and DirectX 12: which
//! shader runs one, what it binds, and how many workgroups it takes. Six places
//! chose this, and two of them did not agree: the first call of Moonshine
//! compiled its shader while it held the lock for that, and never ended.

use super::encoder::{make_group, storage, uniform, Marks, Mat, MatKind};
use super::int8_dot;
use super::wgpu_imp::WgpuGpu;
use super::{prefer_vec4_32, TILE, VEC4_TILE, VEC4_TILE_32};

/// The shaders for one kind of weights.
#[derive(Clone)]
pub(crate) struct Tiles {
    pipe: wgpu::ComputePipeline,
    /// Rows and columns of the output that one workgroup gives.
    tile: (u32, u32),
    /// With tiles of 32 x 32: a small product then has more workgroups, and
    /// more of the GPU works.
    small: Option<wgpu::ComputePipeline>,
}

impl Tiles {
    /// For `kind` weights of `k` columns. The first call compiles the shaders,
    /// so it must not come between `push_scopes` and `pop_scopes`, which hold
    /// the lock that this takes.
    pub(super) fn of(gpu: &WgpuGpu, kind: MatKind, k: u32) -> Result<Self, String> {
        let vec4 = |pipe: Option<&wgpu::ComputePipeline>, small: Option<&wgpu::ComputePipeline>| {
            let (pipe, small) = (pipe?.clone(), small.cloned());
            Some(Self {
                pipe,
                tile: VEC4_TILE,
                small,
            })
        };
        let any = |(pipe, tile): &(wgpu::ComputePipeline, (u32, u32))| Self {
            pipe: pipe.clone(),
            tile: *tile,
            small: None,
        };
        let quads = k.is_multiple_of(4);
        match kind {
            MatKind::F32 => {
                let tiles = quads.then(|| {
                    vec4(
                        gpu.gemm_f32_vec4_pipeline(),
                        gpu.gemm_f32_vec4_32_pipeline(),
                    )
                });
                match tiles.flatten() {
                    Some(tiles) => Ok(tiles),
                    None => gpu.gemm_f32_entry().map(any),
                }
            }
            MatKind::F16 => {
                let tiles = quads.then(|| {
                    vec4(
                        gpu.gemm_f16_vec4_pipeline(),
                        gpu.gemm_f16_vec4_32_pipeline(),
                    )
                });
                match tiles.flatten() {
                    Some(tiles) => Ok(tiles),
                    None => gpu.gemm_f16_entry().map(any),
                }
            }
            MatKind::Int8 if !k.is_multiple_of(32) => {
                Err(format!("no int8 product takes rows of {k} values"))
            }
            MatKind::Int8 => vec4(gpu.int8_tiled_pipeline(), gpu.int8_tiled_32_pipeline())
                .ok_or_else(|| "GPU int8 tiled pipeline is unavailable".into()),
            MatKind::Ternary => match vec4(gpu.ternary_tiled_pipeline(), None) {
                Some(tiles) => Ok(tiles),
                None => Ok(any(&(gpu.ternary_pipeline()?.clone(), (TILE, TILE)))),
            },
        }
    }

    /// The shader for a product of `m x n` values, and its tile.
    pub(crate) fn pick(&self, m: u32, n: u32) -> (&wgpu::ComputePipeline, (u32, u32)) {
        match self.small.as_ref().filter(|_| prefer_vec4_32(m, n)) {
            Some(small) => (small, VEC4_TILE_32),
            None => (&self.pipe, self.tile),
        }
    }

    pub(crate) fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        group: &wgpu::BindGroup,
        m: u32,
        n: u32,
    ) {
        let (pipe, (rows, columns)) = self.pick(m, n);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(n.div_ceil(columns), m.div_ceil(rows), 1);
    }
}

/// The bindings of `y = x * mat`, whose shape is in `slot` of `params`.
pub(super) fn bind(
    gpu: &WgpuGpu,
    mat: &Mat,
    x: wgpu::BindGroupEntry<'_>,
    y: &wgpu::Buffer,
    (params, slot): (&wgpu::Buffer, usize),
) -> wgpu::BindGroup {
    let dummy = gpu.dummy();
    let bias = mat.bias().unwrap_or(dummy);
    let device = gpu.device();
    match mat.kind() {
        MatKind::Ternary | MatKind::Int8 => make_group(
            device,
            gpu.ternary_layout(),
            "trit-product-scaled",
            &[
                x,
                storage(1, mat.weight()),
                storage(2, mat.scales().unwrap_or(dummy)),
                storage(3, y),
                storage(4, bias),
                uniform(5, params, slot),
            ],
        ),
        MatKind::F32 | MatKind::F16 => make_group(
            device,
            gpu.gemm_layout(),
            "trit-product",
            &[
                x,
                storage(1, mat.weight()),
                storage(2, y),
                storage(3, bias),
                uniform(4, params, slot),
            ],
        ),
    }
}

/// Buffers for the quantized input of the product that runs.
#[derive(Clone, Copy, Default)]
pub(crate) struct Quantized<'a> {
    pub int8: Option<(&'static int8_dot::Ops, &'a int8_dot::Input)>,
    /// The product before it left the same int8 input there.
    pub ready: bool,
    pub ternary: Option<&'a wgpu::Buffer>,
}

/// One product of a resident engine.
pub(crate) struct Product {
    tiles: Tiles,
    group: wgpu::BindGroup,
    n: u32,
    /// The same with int8 inputs, where the GPU is fast with them.
    int8: Option<(&'static int8_dot::Ops, int8_dot::Product)>,
    /// Quantizes the input of a ternary product: its shader, bindings, and
    /// scale groups in a row.
    ternary: Option<(wgpu::ComputePipeline, wgpu::BindGroup, u32)>,
    /// The most workgroups in one dimension.
    limit: u32,
}

impl Product {
    /// `y = x * mat` for the shape in slot `at` of a buffer. The shaders have to
    /// be there when error scopes are open (`Tiles::of`).
    pub(super) fn new(
        gpu: &WgpuGpu,
        mat: &Mat,
        (x, y): (&wgpu::Buffer, &wgpu::Buffer),
        at: (&wgpu::Buffer, usize),
        quantized: Quantized<'_>,
    ) -> Result<Self, String> {
        let limit = gpu.device().limits().max_compute_workgroups_per_dimension;
        let tiles = Tiles::of(gpu, mat.kind(), mat.k())?;
        if mat.n().div_ceil(tiles.tile.1) > limit {
            return Err(format!("a product of {} columns is too wide", mat.n()));
        }
        let int8 = quantized.int8.filter(|(ops, _)| ops.takes(mat));
        let int8 = int8.map(|(ops, input)| {
            let new_x = !quantized.ready;
            let product = int8_dot::Product::new(gpu, ops, mat, input, (x, y), at, new_x);
            (ops, product)
        });
        let quantizer = (mat.kind() == MatKind::Ternary).then(|| gpu.quantize_pipeline());
        let ternary = match (quantizer.flatten(), quantized.ternary) {
            (Some(pipe), Some(xq)) => {
                let entries = [storage(0, x), storage(1, xq), uniform(2, at.0, at.1)];
                let layout = gpu.quantize_layout();
                let group = make_group(gpu.device(), layout, "trit-quantize", &entries);
                Some((pipe.clone(), group, mat.k() / 128))
            }
            _ => None,
        };
        let x = match (&ternary, quantized.ternary) {
            (Some(_), Some(xq)) => xq,
            _ => x,
        };
        Ok(Self {
            tiles,
            group: bind(gpu, mat, storage(0, x), y, at),
            n: mat.n(),
            int8,
            ternary,
            limit,
        })
    }

    pub(crate) fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        rows: u32,
        marks: &mut Marks<'_>,
    ) {
        let int8 = self.int8.as_ref();
        if let Some((ops, product)) = int8.filter(|(_, p)| p.fits(rows, self.limit)) {
            marks.at(pass, "gemm");
            product.dispatch(ops, pass, rows);
            return;
        }
        if let Some((pipe, group, groups)) = &self.ternary {
            marks.at(pass, "quant");
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(*groups, rows, 1);
        }
        marks.at(pass, "gemm");
        self.tiles.dispatch(pass, &self.group, rows, self.n);
    }
}
