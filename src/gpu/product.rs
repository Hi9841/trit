//! The matrix products of the resident engines on Vulkan and DirectX 12: which
//! shader runs one, what it binds, and how many workgroups it takes. Six places
//! chose this, and two of them did not agree: the first call of Moonshine
//! compiled its shader while it held the lock for that, and never ended.

use super::encoder::{Mat, MatKind};
use super::int8_dot;
use super::ops::{self, Marks, Part};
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
        let any = |(pipe, tile): &(wgpu::ComputePipeline, (u32, u32))| Self {
            pipe: pipe.clone(),
            tile: *tile,
            small: None,
        };
        let whole = match kind {
            MatKind::Int8 if !k.is_multiple_of(32) => {
                return Err(format!("no int8 product takes rows of {k} values"));
            }
            _ => k.is_multiple_of(4),
        };
        if let Some(tiled) = whole.then(|| gpu.tiled(kind, 64)).flatten() {
            return Ok(Self {
                pipe: tiled.pipe.clone(),
                tile: VEC4_TILE,
                small: gpu.tiled(kind, 32).map(|small| small.pipe.clone()),
            });
        }
        match kind {
            MatKind::F32 => gpu.gemm_f32_entry().map(any),
            MatKind::F16 => gpu.gemm_f16_entry().map(any),
            MatKind::Int8 => Err("GPU int8 tiled pipeline is unavailable".into()),
            MatKind::Ternary => Ok(match gpu.ternary_tiled_pipeline() {
                Some(pipe) => any(&(pipe.clone(), VEC4_TILE)),
                None => any(&(gpu.ternary_pipeline()?.clone(), (TILE, TILE))),
            }),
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
fn bind(
    gpu: &WgpuGpu,
    mat: &Mat,
    (x, y): (Part<'_>, Part<'_>),
    at: (&wgpu::Buffer, usize),
) -> wgpu::BindGroup {
    let none = gpu.dummy();
    let (weight, bias) = (mat.weight().into(), mat.bias().unwrap_or(none).into());
    match mat.kind() {
        MatKind::Ternary | MatKind::Int8 => {
            let buffers = [x, weight, mat.scales().unwrap_or(none).into(), y, bias];
            ops::bind(gpu, gpu.ternary_layout(), buffers, at)
        }
        MatKind::F32 | MatKind::F16 => ops::bind(gpu, gpu.gemm_layout(), [x, weight, y, bias], at),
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
    matrix: Option<wgpu::ComputePipeline>,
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
    pub(super) fn new<'a>(
        gpu: &WgpuGpu,
        mat: &Mat,
        (x, y): (impl Into<Part<'a>>, impl Into<Part<'a>>),
        at: (&wgpu::Buffer, usize),
        quantized: Quantized<'_>,
    ) -> Result<Self, String> {
        let (x, y) = (x.into(), y.into());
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
                let group = ops::bind(gpu, gpu.quantize_layout(), [x, xq.into()], at);
                Some((pipe.clone(), group, mat.k() / 128))
            }
            _ => None,
        };
        let x = match (&ternary, quantized.ternary) {
            (Some(_), Some(xq)) => xq.into(),
            _ => x,
        };
        Ok(Self {
            tiles,
            matrix: None,
            group: bind(gpu, mat, (x, y), at),
            n: mat.n(),
            int8,
            ternary,
            limit,
        })
    }

    /// Only FastConformer encoder products reach the experimental kernels.
    pub(super) fn use_matrices(
        &mut self,
        matrices: &super::xmx::Matrices,
        mat: &Mat,
        which: usize,
    ) {
        if self.int8.is_some() && mat.n().is_multiple_of(64) && mat.k().is_multiple_of(128) {
            self.matrix = Some(matrices.int8.clone());
        } else if matches!(which, 4 | 5)
            && mat.kind() == MatKind::F16
            && mat.k() == 1024
            && matches!(mat.n(), 1024 | 2048)
        {
            self.matrix = matrices.half.clone();
        }
    }

    pub(crate) fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        rows: u32,
        marks: &mut Marks<'_>,
    ) {
        let int8 = self.int8.as_ref();
        if let Some((ops, product)) = int8.filter(|(_, p)| p.fits(rows, self.limit)) {
            if let Some(matrix) = self.matrix.as_ref().filter(|_| rows >= 8) {
                product.matrix_product(ops, pass, rows, matrix, marks);
            } else {
                marks.at(pass, "gemm");
                product.dispatch(ops, pass, rows);
            }
            return;
        }
        if let Some((pipe, group, groups)) = &self.ternary {
            marks.at(pass, "quant");
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(*groups, rows, 1);
        }
        if let Some(pipe) = self
            .matrix
            .as_ref()
            .filter(|_| self.int8.is_none() && rows >= 8)
        {
            marks.at(pass, "xmx_half");
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(self.n / 64, rows.div_ceil(64), 1);
        } else {
            marks.at(pass, "gemm");
            self.tiles.dispatch(pass, &self.group, rows, self.n);
        }
    }
}
