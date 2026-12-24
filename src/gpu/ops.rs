//! What the resident engines on Vulkan and DirectX 12 are made of: shaders and
//! the buffers they bind, the constants of each, the steps of a pass, and the
//! time that each step takes.

use super::pipeline_many;
use super::product::Product;
use super::wgpu_imp::WgpuGpu;
use std::num::NonZeroU64;

/// Timestamps of one submission. 24 layers use about 630.
const STAMPS: u32 = 1024;
/// Bytes from the constants of one step to those of the next.
pub(crate) const STRIDE: usize = 256;
/// Values that one workgroup of an element-wise shader takes.
pub(crate) const LANE: u32 = 256;

/// The constants of the steps of an engine, a slot of `STRIDE` bytes for each.
pub(crate) struct Params {
    pub buffer: wgpu::Buffer,
    bytes: Vec<u8>,
}

impl Params {
    pub(super) fn new(gpu: &WgpuGpu, slots: usize) -> Result<Self, String> {
        let align = gpu.device().limits().min_uniform_buffer_offset_alignment as usize;
        if align > STRIDE {
            return Err(format!("GPU uniform alignment is {align}, above {STRIDE}"));
        }
        let bytes = vec![0u8; slots * STRIDE];
        let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-params"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self { buffer, bytes })
    }

    /// Slot `slot` in the order of the shader's `Params`, an f32 by its bits.
    pub(crate) fn set<const N: usize>(&mut self, slot: usize, words: [u32; N]) {
        self.set_after(slot, 0, words);
    }

    /// The words of slot `slot` from word `from` on.
    pub(crate) fn set_after<const N: usize>(&mut self, slot: usize, from: usize, words: [u32; N]) {
        let start = slot * STRIDE + 4 * from;
        self.bytes[start..start + 4 * N].copy_from_slice(bytemuck::bytes_of(&words));
    }

    pub(crate) fn slots(&self) -> usize {
        self.bytes.len() / STRIDE
    }

    /// The next submission reads what `set` gave.
    pub(crate) fn write(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.buffer, 0, &self.bytes);
    }
}

/// A shader. Its bindings are its storage buffers and then its constants.
#[derive(Clone)]
pub(crate) struct Op {
    pub layout: wgpu::BindGroupLayout,
    pub pipe: wgpu::ComputePipeline,
    name: &'static str,
}

impl Op {
    /// `access` has a letter for each storage buffer of `entry`: `r` when the
    /// shader reads it, `w` when it writes it.
    pub(super) fn new(
        gpu: &WgpuGpu,
        access: &str,
        source: &str,
        entry: &'static str,
    ) -> Result<Self, String> {
        let mut ops = Self::new_many(gpu, &[(access, source, entry)])?;
        Ok(ops.pop().unwrap())
    }

    /// Compiles several shaders together so DX12 compiles misses in parallel
    /// and reads cached bytecode in one pass.
    pub(super) fn new_many(
        gpu: &WgpuGpu,
        specs: &[(&str, &str, &'static str)],
    ) -> Result<Vec<Self>, String> {
        let layouts: Vec<_> = specs
            .iter()
            .map(|(access, _, entry)| layout(gpu.device(), access, entry))
            .collect();
        let items: Vec<_> = layouts
            .iter()
            .zip(specs)
            .map(|(layout, (_, source, entry))| (layout, *source, *entry, *entry))
            .collect();
        let pipes = pipeline_many(gpu, &items)?;
        Ok(layouts
            .into_iter()
            .zip(pipes)
            .zip(specs)
            .map(|((layout, pipe), (_, _, name))| Self { layout, pipe, name })
            .collect())
    }

    /// A shader that is made elsewhere.
    pub(super) fn of(
        layout: &wgpu::BindGroupLayout,
        pipe: &wgpu::ComputePipeline,
        name: &'static str,
    ) -> Self {
        Self {
            layout: layout.clone(),
            pipe: pipe.clone(),
            name,
        }
    }

    /// The shader with these buffers, in the order of its bindings, and the
    /// constants in slot `at.1` of `at.0`.
    pub(super) fn bind<'a>(
        &self,
        gpu: &WgpuGpu,
        buffers: impl IntoIterator<Item = impl Into<Part<'a>>>,
        at: (&wgpu::Buffer, usize),
    ) -> wgpu::BindGroup {
        bind(gpu, &self.layout, buffers, at)
    }

    pub(super) fn step<'a>(
        &self,
        gpu: &WgpuGpu,
        buffers: impl IntoIterator<Item = impl Into<Part<'a>>>,
        at: (&wgpu::Buffer, usize),
        groups: Groups,
    ) -> Step {
        Step::Run {
            name: self.name,
            pipe: self.pipe.clone(),
            group: self.bind(gpu, buffers, at),
            groups,
        }
    }

    pub(crate) fn run(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        group: &wgpu::BindGroup,
        (x, y): (u32, u32),
    ) {
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
}

/// The bindings of a shader: storage buffers as `Op::new` describes them, and
/// then constants.
pub(crate) fn layout(device: &wgpu::Device, access: &str, label: &str) -> wgpu::BindGroupLayout {
    let storage = access.chars().map(|c| wgpu::BufferBindingType::Storage {
        read_only: c == 'r',
    });
    let entries: Vec<_> = (0..)
        .zip(storage.chain([wgpu::BufferBindingType::Uniform]))
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

/// A buffer, from one of its bytes on.
#[derive(Clone, Copy)]
pub(crate) struct Part<'a>(pub &'a wgpu::Buffer, pub u64);

impl<'a> From<&'a wgpu::Buffer> for Part<'a> {
    fn from(buffer: &'a wgpu::Buffer) -> Self {
        Self(buffer, 0)
    }
}

/// `Op::bind` for a layout that other code keeps.
pub(super) fn bind<'a>(
    gpu: &WgpuGpu,
    layout: &wgpu::BindGroupLayout,
    buffers: impl IntoIterator<Item = impl Into<Part<'a>>>,
    (params, slot): (&wgpu::Buffer, usize),
) -> wgpu::BindGroup {
    let binding = |buffer, offset, size| {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset,
            size,
        })
    };
    let storage = buffers.into_iter().map(|part| {
        let Part(buffer, offset) = part.into();
        binding(buffer, offset, None)
    });
    let constants = binding(
        params,
        (slot * STRIDE) as u64,
        NonZeroU64::new(STRIDE as u64),
    );
    let entries: Vec<_> = (0..)
        .zip(storage.chain([constants]))
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

/// The workgroups of a step over a number of rows.
#[derive(Clone, Copy)]
pub(crate) enum Groups {
    /// The same for any number of rows.
    Fixed(u32, u32),
    /// One for each so many rows, and all that `.1` times.
    Rows(u32, u32),
    /// So many for each row, and all that `.1` times.
    Times(u32, u32),
    /// Element-wise over rows of so many values.
    Values(u32),
    /// The same over two dimensions, at most `.1` in each.
    Grid(u32, u32),
    /// So many across, and a line of them for each row.
    Across(u32),
    /// One for `.0` by `.1` pairs of rows, `.2` times.
    Square(u32, u32, u32),
    /// `.0` across for each `.1` rows, `.2` times.
    Columns(u32, u32, u32),
}

impl Groups {
    pub(crate) fn of(self, rows: u32) -> [u32; 3] {
        let (x, y) = match self {
            Self::Fixed(x, y) => (x, y),
            Self::Rows(each, y) => (rows.div_ceil(each), y),
            Self::Times(x, y) => (rows.saturating_mul(x), y),
            Self::Values(width) => (rows.saturating_mul(width).div_ceil(LANE), 1),
            Self::Grid(width, limit) => {
                let groups = rows.saturating_mul(width).div_ceil(LANE).max(1);
                let x = groups.min(limit);
                (x, groups.div_ceil(x))
            }
            Self::Across(x) => (x, rows),
            Self::Square(x, y, z) => return [rows.div_ceil(x), rows.div_ceil(y), z],
            Self::Columns(x, y, z) => return [x, rows.div_ceil(y), z],
        };
        [x, y, 1]
    }
}

/// One step of a pass, with all that it binds.
pub(crate) enum Step {
    Run {
        name: &'static str,
        pipe: wgpu::ComputePipeline,
        group: wgpu::BindGroup,
        groups: Groups,
    },
    /// A matrix product, whose input has `.1` rows for each row of the pass.
    Product(Product, u32),
}

/// Records `steps` over `rows` rows.
pub(crate) fn run(
    steps: &[Step],
    pass: &mut wgpu::ComputePass<'_>,
    rows: u32,
    marks: &mut Marks<'_>,
) {
    for step in steps {
        match step {
            Step::Run {
                name,
                pipe,
                group,
                groups,
            } => {
                marks.at(pass, name);
                let [x, y, z] = groups.of(rows);
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(x, y, z);
            }
            Step::Product(product, each) => product.dispatch(pass, rows * each, marks),
        }
    }
}

/// A buffer that shaders read and write and that copies start or end at, or
/// why this GPU cannot have it.
pub(crate) fn storage(
    device: &wgpu::Device,
    label: &str,
    bytes: usize,
) -> Result<wgpu::Buffer, String> {
    let size = bytes.max(16).next_multiple_of(16) as u64;
    let limits = device.limits();
    if size > limits.max_buffer_size || size > limits.max_storage_buffer_binding_size {
        return Err(format!(
            "{label} is {size} bytes, above the GPU buffer limit"
        ));
    }
    Ok(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }))
}

/// A buffer for `read_mapped`.
pub(crate) fn readback(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("trit-readback"),
        size: bytes.next_multiple_of(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The names of the steps that a pass recorded with a timestamp before each.
pub(crate) struct Marks<'a> {
    queries: Option<&'a wgpu::QuerySet>,
    names: Vec<&'static str>,
}

impl Marks<'_> {
    pub(crate) fn none() -> Self {
        Self {
            queries: None,
            names: Vec::new(),
        }
    }

    pub(crate) fn at(&mut self, pass: &mut wgpu::ComputePass<'_>, name: &'static str) {
        let slot = self.names.len() as u32;
        if let Some(queries) = self.queries.filter(|_| slot < STAMPS) {
            pass.write_timestamp(queries, slot);
            self.names.push(name);
        }
    }

    pub(crate) fn into_names(self) -> Vec<&'static str> {
        self.names
    }
}

/// The timestamps of one submission, for `TRIT_GPU_PROFILE=1`.
pub(crate) struct Stamps(Option<wgpu::QuerySet>);

impl Stamps {
    pub(crate) fn new(device: &wgpu::Device, on: bool) -> Self {
        Self(on.then(|| {
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("trit-stamps"),
                ty: wgpu::QueryType::Timestamp,
                count: STAMPS,
            })
        }))
    }

    pub(crate) fn marks(&self) -> Marks<'_> {
        Marks {
            queries: self.0.as_ref(),
            names: Vec::new(),
        }
    }

    /// Submits `encoder`. With stamps, waits for it and logs the time of each
    /// name in `names`.
    pub(crate) fn submit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        names: &[&'static str],
    ) {
        let bytes = 8 * names.len() as u64;
        let Some(queries) = self.0.as_ref().filter(|_| bytes > 0) else {
            if let Ok(gpu) = super::Gpu::get() {
                if !gpu.is_cuda() {
                    gpu.wgpu().flush_uploads();
                }
            }
            queue.submit([encoder.finish()]);
            return;
        };
        let resolved = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-stamps"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = readback(device, bytes);
        encoder.resolve_query_set(queries, 0..names.len() as u32, &resolved, 0);
        encoder.copy_buffer_to_buffer(&resolved, 0, &read, 0, bytes);
        if let Ok(gpu) = super::Gpu::get() {
            if !gpu.is_cuda() {
                gpu.wgpu().flush_uploads();
            }
        }
        queue.submit([encoder.finish()]);
        let ticks = super::read_mapped(&read, bytes, "gpu timestamp read", |view| {
            let words = view.as_chunks::<8>().0.iter();
            Ok(words.map(|b| u64::from_le_bytes(*b)).collect::<Vec<_>>())
        });
        match ticks {
            Ok(ticks) => report_times(queue.get_timestamp_period(), names, &ticks),
            Err(error) => crate::log(&format!("gpu profile read failed ({error})")),
        }
    }
}

fn report_times(period_ns: f32, names: &[&str], ticks: &[u64]) {
    if ticks.len() < 2 {
        crate::log(&format!("gpu profile has {} stamps", ticks.len()));
        return;
    }
    let mut totals: Vec<(&str, f64)> = Vec::new();
    for (pair, name) in ticks.windows(2).zip(names) {
        let ms = pair[1].saturating_sub(pair[0]) as f64 * f64::from(period_ns) / 1.0e6;
        match totals.iter_mut().find(|total| total.0 == *name) {
            Some(total) => total.1 += ms,
            None => totals.push((name, ms)),
        }
    }
    totals.sort_by(|left, right| right.1.total_cmp(&left.1));
    let sum: f64 = totals.iter().map(|total| total.1).sum();
    crate::log(&format!("gpu profile {sum:.1} ms"));
    for (name, ms) in totals {
        crate::log(&format!("gpu profile {name} {ms:.1} ms"));
    }
}
