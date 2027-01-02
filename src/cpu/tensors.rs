//! Reads `.safetensors` files: a little-endian u64 header length, a JSON
//! header with dtype, shape, and byte range per tensor, then the raw data.
//! A large model comes in shards that `model.safetensors.index.json` lists.
//! Tensors are read from the files one at a time. Reading the whole 178 MB
//! file into one buffer kept that memory in the process after load.

use super::gemm::{Blocks, Precision};
use super::ggml_quants::Q8_0_BYTES;
use super::q4_0::{Q4_0_BLOCK, Q4_0_BYTES};
use crate::Device;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// The weight file of a model folder, or the index of its shards.
pub const WEIGHTS: &str = "model.safetensors";
pub const SHARD_INDEX: &str = "model.safetensors.index.json";

/// A file that many threads read. Windows runs the reads of one handle one
/// after the other, so the threads share a few handles to the same file. With
/// one, 8 threads read the 2.5 GB of Parakeet v3 in 0.5 s, and half of that
/// with these.
struct Source {
    file: File,
    #[cfg(windows)]
    more: [std::sync::OnceLock<Option<File>>; 7],
}

impl Source {
    fn new(file: File) -> Self {
        Self {
            file,
            #[cfg(windows)]
            more: Default::default(),
        }
    }

    #[cfg(not(windows))]
    fn handle(&self) -> &File {
        &self.file
    }

    /// The handle of this thread, or the first one when the system gives no more.
    #[cfg(windows)]
    fn handle(&self) -> &File {
        use std::os::windows::io::{AsRawHandle, FromRawHandle};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use windows::Win32::Foundation::{GENERIC_READ, HANDLE};
        use windows::Win32::Storage::FileSystem::{
            ReOpenFile, FILE_FLAGS_AND_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE,
        };
        static THREADS: AtomicUsize = AtomicUsize::new(0);
        thread_local!(static THREAD: usize = THREADS.fetch_add(1, Ordering::Relaxed));
        let place = THREAD.with(|thread| *thread) % (self.more.len() + 1);
        let Some(slot) = self.more.get(place) else {
            return &self.file;
        };
        let again = || {
            let own = HANDLE(self.file.as_raw_handle());
            let share = FILE_SHARE_READ | FILE_SHARE_WRITE;
            // Not by its path: that can name another file by now.
            // SAFETY: `own` is an open handle.
            let handle =
                unsafe { ReOpenFile(own, GENERIC_READ.0, share, FILE_FLAGS_AND_ATTRIBUTES(0)) };
            // SAFETY: the handle is new, and only this `File` has it.
            handle
                .ok()
                .map(|handle| unsafe { File::from_raw_handle(handle.0) })
        };
        slot.get_or_init(again).as_ref().unwrap_or(&self.file)
    }
}

pub struct Tensors {
    files: Vec<Source>,
    entries: HashMap<String, Entry>,
    precision: Precision,
    device: Device,
    /// A GGUF file: under `Precision::Auto` each tensor keeps the type it is
    /// stored in (`precision_of`), as the runtime that wrote it runs it.
    native: bool,
}

struct Entry {
    dtype: String,
    /// Index into `files`.
    file: usize,
    /// Byte range in the file.
    start: usize,
    end: usize,
    /// `rows x cols` of a Fermion record (`super::fermion`), which `f32`
    /// expands; `dtype` is its kind.
    matrix: Option<(usize, usize)>,
}

impl Tensors {
    /// Opens the weights of a model folder (`WEIGHTS`, or the shards that
    /// `SHARD_INDEX` lists); `Dense::load` stores its dense layers as
    /// `precision` says. `device` is `Cpu` or `Gpu` after `Auto` is resolved;
    /// `Dense::load` and `Ternary::from_base3` upload a GPU copy when it is `Gpu`.
    pub fn open_dir(dir: &Path, precision: Precision, device: Device) -> Result<Self, String> {
        let single = dir.join(WEIGHTS);
        if single.is_file() {
            return Self::open_files(&[single.as_path()], precision, device);
        }
        let index = dir.join(SHARD_INDEX);
        let text = match std::fs::read_to_string(&index) {
            Ok(text) => text,
            // A missing index names the index. A present file that cannot be
            // read keeps the `model.safetensors` path.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(format!("Could not read {}: {e}", index.display()));
            }
            Err(e) => return Err(format!("Could not read {}: {e}", single.display())),
        };
        let json: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("{} is not JSON: {e}", index.display()))?;
        let mut shards: Vec<&str> = json["weight_map"]
            .as_object()
            .ok_or_else(|| format!("{} has no weight_map", index.display()))?
            .values()
            .filter_map(serde_json::Value::as_str)
            .collect();
        shards.sort_unstable();
        shards.dedup();
        let paths: Vec<_> = shards.iter().map(|shard| dir.join(shard)).collect();
        let paths: Vec<&Path> = paths.iter().map(|p| p.as_path()).collect();
        Self::open_files(&paths, precision, device)
    }

    /// Opens PyTorch checkpoints (`.pth`, `.pt`): `(path, prefix)` pairs,
    /// where each tensor's name starts with the prefix (`"voices.af_heart"`).
    /// Dense layers are stored as `precision` says.
    pub fn open_torch(files: &[(&Path, &str)], precision: Precision) -> Result<Self, String> {
        let mut opened = Vec::with_capacity(files.len());
        let mut entries = HashMap::new();
        for (path, prefix) in files {
            let error = |e: std::io::Error| format!("Could not read {}: {e}", path.display());
            let file = File::open(path).map_err(error)?;
            let total = usize::try_from(file.metadata().map_err(error)?.len())
                .map_err(|_| format!("{}: file exceeds address space", path.display()))?;
            let found = super::torch_file::tensors(&file, total)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            for tensor in found {
                let name = match (prefix.is_empty(), tensor.name.is_empty()) {
                    (true, _) => tensor.name,
                    (false, true) => prefix.to_string(),
                    (false, false) => format!("{prefix}.{}", tensor.name),
                };
                entries.insert(
                    name,
                    Entry {
                        dtype: tensor.dtype.to_string(),
                        file: opened.len(),
                        start: tensor.start,
                        end: tensor.end,
                        matrix: None,
                    },
                );
            }
            opened.push(Source::new(file));
        }
        Ok(Self {
            files: opened,
            entries,
            precision,
            device: Device::Cpu,
            native: false,
        })
    }

    /// Opens the PyTorch checkpoint at `base..base + len` of `path` (the
    /// `model_weights.ckpt` of a `.nemo` archive). `rename` gives each
    /// tensor its Trit name, or `None` to leave it out.
    pub fn open_torch_in(
        path: &Path,
        (base, len): (usize, usize),
        rename: impl Fn(&str) -> Option<String>,
        precision: Precision,
        device: Device,
    ) -> Result<Self, String> {
        let error = |e: std::io::Error| format!("Could not read {}: {e}", path.display());
        let file = File::open(path).map_err(error)?;
        super::store::will_read(len as u64);
        let found = super::torch_file::tensors_in(&file, base, len)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let entries = found
            .into_iter()
            .filter_map(|tensor| {
                let name = rename(&tensor.name)?;
                Some((
                    name,
                    Entry {
                        dtype: tensor.dtype.to_string(),
                        file: 0,
                        start: tensor.start,
                        end: tensor.end,
                        matrix: None,
                    },
                ))
            })
            .collect();
        Ok(Self {
            files: vec![Source::new(file)],
            entries,
            precision,
            device,
            native: false,
        })
    }

    fn open_files(paths: &[&Path], precision: Precision, device: Device) -> Result<Self, String> {
        let mut files = Vec::with_capacity(paths.len());
        let mut entries = HashMap::new();
        for path in paths {
            let error = |e: std::io::Error| format!("Could not read {}: {e}", path.display());
            let file = File::open(path).map_err(error)?;
            let raw_total = file.metadata().map_err(error)?.len();
            let total = usize::try_from(raw_total)
                .map_err(|_| format!("{}: file exceeds address space", path.display()))?;
            super::store::will_read(raw_total);
            let mut length = [0u8; 8];
            read_at(&file, &mut length, 0).map_err(error)?;
            let header_len = usize::try_from(u64::from_le_bytes(length))
                .map_err(|_| "safetensors header runs past the end of the file")?;
            let data_start = 8usize
                .checked_add(header_len)
                .filter(|end| *end <= total)
                .ok_or("safetensors header runs past the end of the file")?;
            let mut header = vec![0u8; header_len];
            read_at(&file, &mut header, 8).map_err(error)?;
            parse_header(&header, (files.len(), data_start, total), &mut entries)?;
            files.push(Source::new(file));
        }
        Ok(Self {
            files,
            entries,
            precision,
            device,
            native: false,
        })
    }

    /// Opens a GGUF file's tensors: `(name, dtype, start, end)`, byte ranges
    /// of `path`. Its types are kept under `Precision::Auto`.
    pub fn open_gguf(
        path: &Path,
        tensors: Vec<(String, String, usize, usize)>,
        precision: Precision,
        device: Device,
    ) -> Result<Self, String> {
        let error = |e: std::io::Error| format!("Could not read {}: {e}", path.display());
        let file = File::open(path).map_err(error)?;
        let total: u64 = tensors
            .iter()
            .filter_map(|(_, _, start, end)| end.checked_sub(*start))
            .fold(0u64, |acc, len| acc.saturating_add(len as u64));
        super::store::will_read(total);
        let entries = tensors
            .into_iter()
            .map(|(name, dtype, start, end)| {
                (
                    name,
                    Entry {
                        dtype,
                        file: 0,
                        start,
                        end,
                        matrix: None,
                    },
                )
            })
            .collect();
        Ok(Self {
            files: vec![Source::new(file)],
            entries,
            precision,
            device,
            native: true,
        })
    }

    /// Opens the records of a Fermion container, byte ranges of `path`. An
    /// `fp16` record is read as F16; the other kinds are expanded as they
    /// are read.
    pub fn open_fermion(
        path: &Path,
        records: &[super::fermion::Record],
        precision: Precision,
        device: Device,
    ) -> Result<Self, String> {
        let error = |e: std::io::Error| format!("Could not read {}: {e}", path.display());
        let file = File::open(path).map_err(error)?;
        let total: u64 = records
            .iter()
            .filter_map(|r| r.end.checked_sub(r.start))
            .fold(0u64, |acc, len| acc.saturating_add(len as u64));
        super::store::will_read(total);
        let entries = records
            .iter()
            .map(|r| {
                let (dtype, matrix) = match super::fermion::dtype(&r.kind) {
                    Some("F16") => ("F16".to_string(), None),
                    Some(kind) => (kind.to_string(), Some(r.matrix)),
                    None => (r.kind.clone(), Some(r.matrix)),
                };
                let entry = Entry {
                    dtype,
                    file: 0,
                    start: r.start,
                    end: r.end,
                    matrix,
                };
                (r.name.clone(), entry)
            })
            .collect();
        Ok(Self {
            files: vec![Source::new(file)],
            entries,
            precision,
            device,
            native: false,
        })
    }

    /// True when `name` is a GGUF `BF16` tensor under `Precision::Auto`,
    /// which `Dense` keeps natively as 2-byte `Bf16` (exact `f32` widening
    /// with half the memory and bandwidth).
    pub fn is_native_bf16(&self, name: &str) -> bool {
        self.precision == Precision::Auto && self.native && self.dtype_of(name) == Some("BF16")
    }

    /// True when `name` is a GGUF `Q4_0` tensor under `Precision::Auto`,
    /// which `Dense` keeps natively packed as 4-bit nibbles.
    pub fn is_native_q4_0(&self, name: &str) -> bool {
        self.precision == Precision::Auto && self.native && self.dtype_of(name) == Some("Q4_0")
    }

    /// Reads a raw `BF16` tensor of `len` values as `Bf16` without widening.
    pub fn bf16_bits(&self, name: &str, len: usize) -> Result<Vec<super::fgemm::Bf16>, String> {
        let entry = self.entry(name)?;
        if entry.dtype != "BF16" {
            return Err(format!(
                "tensor {name} has dtype {}, expected BF16",
                entry.dtype
            ));
        }
        let count = (entry.end - entry.start) / 2;
        if count != len || !(entry.end - entry.start).is_multiple_of(2) {
            return Err(format!("tensor {name} has {count} values, expected {len}"));
        }
        let mut bits = Vec::with_capacity(len);
        self.chunks(name, entry, |bytes| {
            bits.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| super::fgemm::Bf16(u16::from_le_bytes(*b))),
            );
        })?;
        Ok(bits)
    }

    /// How to store tensor `name`: the precision the caller asked for, or,
    /// under `Precision::Auto` in a GGUF file, the type it is stored in
    /// (Q8_0, F16, or F32; Q8_0 for ggml's other block types).
    pub fn precision_of(&self, name: &str) -> Precision {
        if self.precision != Precision::Auto || !self.native {
            return self.precision;
        }
        match self.entries.get(name).map(|entry| entry.dtype.as_str()) {
            // No kernel runs ggml's other block types: they are expanded at
            // load and held as Q8_0 (`ggml_quants`).
            Some(dtype) if super::ggml_quants::BlockType::from_name(dtype).is_some() => {
                Precision::Q8_0
            }
            Some("Q8_0") => Precision::Q8_0,
            Some("F16") => Precision::F16,
            Some("BF16") | Some("F32") => Precision::F32,
            _ => Precision::Auto,
        }
    }

    /// Reads a `Q8_0` tensor of `len` values to the end of `codes` and `scales`,
    /// 1 MB at a time, so there is no second copy of it.
    pub fn read_q8_0_into(
        &self,
        name: &str,
        len: usize,
        codes: &mut Vec<i8>,
        scales: &mut Vec<f32>,
    ) -> Result<(), String> {
        let entry = self.entry(name)?;
        if entry.dtype != "Q8_0" {
            let blocks = Blocks::quantize(&self.f32_len(name, len)?);
            codes.extend_from_slice(&blocks.codes);
            scales.extend_from_slice(&blocks.scales);
            return Ok(());
        }
        let actual = entry
            .end
            .checked_sub(entry.start)
            .ok_or_else(|| format!("tensor {name} has inverted byte range"))?;
        let count = (actual / Q8_0_BYTES).saturating_mul(32);
        if !len.is_multiple_of(32)
            || actual % Q8_0_BYTES != 0
            || count != len
            || (len / 32).checked_mul(Q8_0_BYTES) != Some(actual)
        {
            return Err(format!("tensor {name} has {count} values, expected {len}"));
        }
        let n_blocks = len / 32;
        codes.reserve(len);
        scales.reserve(n_blocks);
        self.chunks_of(name, entry, Q8_0_BYTES, |bytes| {
            // Whole blocks: value by value, a thread gave a GPU 0.6 GB each second.
            for block in bytes.as_chunks::<Q8_0_BYTES>().0 {
                let ([low, high], values) = block.split_first_chunk().expect("a block");
                scales.push(f16_to_f32(u16::from_le_bytes([*low, *high])));
                let values: &[u8; 32] = values.try_into().expect("32 values");
                codes.extend_from_slice(&values.map(|value| value as i8));
            }
        })
    }

    /// The tensor as Q8_0 blocks of `len` values: as stored when its dtype
    /// is Q8_0, else quantized as ggml quantizes (`Blocks::quantize`).
    pub fn q8_0(&self, name: &str, len: usize) -> Result<Blocks, String> {
        let mut codes = Vec::with_capacity(len);
        let mut scales = Vec::with_capacity(len / 32);
        self.read_q8_0_into(name, len, &mut codes, &mut scales)?;
        Ok(Blocks { codes, scales })
    }

    /// Streams a `Q4_0` tensor of `len` elements block by block using an
    /// 18-byte-aligned 1 MB chunk buffer, checking byte length before allocating.
    pub fn visit_q4_0(
        &self,
        name: &str,
        len: usize,
        each: &mut dyn FnMut(usize, &[u8; Q4_0_BYTES]),
    ) -> Result<(), String> {
        let entry = self.entry(name)?;
        if entry.dtype != "Q4_0" {
            return Err(format!(
                "tensor {name} has dtype {}, expected Q4_0",
                entry.dtype
            ));
        }
        if !len.is_multiple_of(Q4_0_BLOCK) {
            return Err(format!(
                "Q4_0 tensor {name} length {len} is not a multiple of {Q4_0_BLOCK}"
            ));
        }
        let blocks = len / Q4_0_BLOCK;
        let expected_bytes = blocks
            .checked_mul(Q4_0_BYTES)
            .ok_or_else(|| format!("Q4_0 tensor {name}: byte size overflow"))?;
        let actual_bytes = entry
            .end
            .checked_sub(entry.start)
            .ok_or_else(|| format!("tensor {name} has inverted byte range"))?;
        if actual_bytes != expected_bytes {
            return Err(format!(
                "Q4_0 tensor {name} has {actual_bytes} bytes, expected {expected_bytes}"
            ));
        }
        let mut blk = 0usize;
        self.chunks_of(name, entry, Q4_0_BYTES, |bytes| {
            for raw in bytes.as_chunks::<Q4_0_BYTES>().0 {
                each(blk, raw);
                blk += 1;
            }
        })
    }

    /// `Cpu`, or `Gpu` when this load uploads weight copies.
    pub fn device(&self) -> Device {
        self.device
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub(crate) fn dtype_of(&self, name: &str) -> Option<&str> {
        self.entries.get(name).map(|e| e.dtype.as_str())
    }

    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    pub(crate) fn raw_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let entry = self.entry(name)?;
        self.raw(name, entry)
    }

    fn entry(&self, name: &str) -> Result<&Entry, String> {
        self.entries
            .get(name)
            .ok_or_else(|| format!("model file has no tensor {name}"))
    }

    fn raw(&self, name: &str, entry: &Entry) -> Result<Vec<u8>, String> {
        let len = entry
            .end
            .checked_sub(entry.start)
            .ok_or_else(|| format!("tensor {name} has inverted byte range"))?;
        let mut bytes = vec![0u8; len];
        read_at(
            self.files[entry.file].handle(),
            &mut bytes,
            entry.start as u64,
        )
        .map_err(|e| format!("Could not read tensor {name}: {e}"))?;
        Ok(bytes)
    }

    /// Calls `each` with the tensor's bytes, 1 MB at a time, so a large
    /// tensor never exists twice in memory (raw and converted).
    fn chunks(&self, name: &str, entry: &Entry, each: impl FnMut(&[u8])) -> Result<(), String> {
        self.chunks_of(name, entry, 1, each)
    }

    /// Calls `each` with `align`-aligned slices of the tensor's bytes, up to
    /// about 1 MB at a time.
    fn chunks_of(
        &self,
        name: &str,
        entry: &Entry,
        align: usize,
        mut each: impl FnMut(&[u8]),
    ) -> Result<(), String> {
        let total = entry
            .end
            .checked_sub(entry.start)
            .ok_or_else(|| format!("tensor {name} has inverted byte range"))?;
        let chunk = ((1 << 20) / align.max(1)).max(1) * align.max(1);
        let file = self.files[entry.file].handle();
        let mut buffer = vec![0u8; chunk.min(total)];
        let mut at = entry.start;
        while at < entry.end {
            let len = chunk.min(entry.end - at);
            read_at(file, &mut buffer[..len], at as u64)
                .map_err(|e| format!("Could not read tensor {name}: {e}"))?;
            each(&buffer[..len]);
            at += len;
        }
        Ok(())
    }

    fn decode_floats(dtype: &str, bytes: &[u8], out: &mut Vec<f32>) {
        match dtype {
            "F32" => out.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            ),
            "F16" => out.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16_to_f32(u16::from_le_bytes(*b))),
            ),
            _ => out.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)),
            ),
        }
    }

    /// The tensor as f32 values, from F32, F16, BF16, or Q8_0 storage.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let entry = self.entry(name)?;
        if let Some((rows, cols)) = entry.matrix {
            return super::fermion::expand(&entry.dtype, &self.raw(name, entry)?, rows, cols)
                .map_err(|e| format!("tensor {name}: {e}"));
        }
        if entry.dtype == "Q8_0" {
            let actual = entry
                .end
                .checked_sub(entry.start)
                .ok_or_else(|| format!("tensor {name} has inverted byte range"))?;
            let count = (actual / Q8_0_BYTES)
                .checked_mul(32)
                .ok_or_else(|| format!("tensor {name}: element count overflow"))?;
            return Ok(self.q8_0(name, count)?.to_f32());
        }
        if let Some(block) = super::ggml_quants::BlockType::from_name(&entry.dtype) {
            return Ok(block.expand(&self.raw(name, entry)?));
        }
        let width = match entry.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            other => return Err(format!("tensor {name} has dtype {other}, not a float")),
        };
        let mut values = Vec::with_capacity((entry.end - entry.start) / width);
        let dtype = entry.dtype.as_str();
        self.chunks_of(name, entry, width, |bytes| {
            Self::decode_floats(dtype, bytes, &mut values);
        })?;
        Ok(values)
    }

    /// Checks the element count, so a wrong config cannot index past a tensor.
    pub fn f32_len(&self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let values = self.f32(name)?;
        if values.len() != len {
            return Err(format!(
                "tensor {name} has {} values, expected {len}",
                values.len()
            ));
        }
        Ok(values)
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    fn quantize_span(values: &[f32], group: usize, dst_codes: &mut [i8], dst_scales: &mut [f32]) {
        use super::int8::{group_scale, quantize_code};
        for ((span, codes), scale) in values
            .chunks_exact(group)
            .zip(dst_codes.chunks_exact_mut(group))
            .zip(dst_scales.iter_mut())
        {
            let max = span.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let sc = group_scale(max);
            *scale = sc;
            for (dst, &v) in codes.iter_mut().zip(span) {
                *dst = quantize_code(v, sc);
            }
        }
    }

    /// Streams a row-major `[rows, k]` float tensor straight into `i8` codes and
    /// per-`group` `f32` scales (matching `Int8::quantize_named` bit-for-bit)
    /// without materializing a full `Vec<f32>` copy of the matrix on the heap.
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn quantize_int8_into(
        &self,
        name: &str,
        rows: usize,
        k: usize,
        group: usize,
        dst_codes: &mut [i8],
        dst_scales: &mut [f32],
    ) -> Result<(), String> {
        let len = rows
            .checked_mul(k)
            .ok_or_else(|| format!("tensor {name}: element count overflow"))?;
        if group == 0
            || !k.is_multiple_of(group)
            || dst_codes.len() != len
            || dst_scales.len() != len / group
        {
            return Err(format!("tensor {name}: invalid int8 destination buffer"));
        }
        let entry = self.entry(name)?;
        let width = match entry.dtype.as_str() {
            "F32" if entry.matrix.is_none() => 4usize,
            "F16" | "BF16" if entry.matrix.is_none() => 2usize,
            _ => {
                let w = self.f32_len(name, len)?;
                Self::quantize_span(&w, group, dst_codes, dst_scales);
                return Ok(());
            }
        };
        let expected_bytes = len
            .checked_mul(width)
            .ok_or_else(|| format!("tensor {name}: byte length overflow"))?;
        let actual = entry
            .end
            .checked_sub(entry.start)
            .ok_or_else(|| format!("tensor {name} has inverted byte range"))?;
        if actual != expected_bytes {
            return Err(format!(
                "tensor {name} has {} values, expected {len}",
                actual / width
            ));
        }
        let dtype = entry.dtype.as_str();
        let mut buf = Vec::new();
        let mut at = 0usize;
        self.chunks_of(name, entry, group * width, |bytes| {
            buf.clear();
            Self::decode_floats(dtype, bytes, &mut buf);
            let n = buf.len();
            Self::quantize_span(
                &buf,
                group,
                &mut dst_codes[at..at + n],
                &mut dst_scales[at / group..(at + n) / group],
            );
            at += n;
        })
    }

    /// The tensor as f16 bits with `len` values. F16 is read as stored;
    /// F32 and BF16 are rounded to the nearest f16 as they are read.
    pub fn f16_bits(&self, name: &str, len: usize) -> Result<Vec<u16>, String> {
        let entry = self.entry(name)?;
        if entry.dtype == "Q8_0"
            || entry.matrix.is_some()
            || super::ggml_quants::BlockType::from_name(&entry.dtype).is_some()
        {
            return Ok(self
                .f32_len(name, len)?
                .into_iter()
                .map(f32_to_f16)
                .collect());
        }
        let width = match entry.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            other => return Err(format!("tensor {name} has dtype {other}, not a float")),
        };
        let count = (entry.end - entry.start) / width;
        if count != len {
            return Err(format!("tensor {name} has {count} values, expected {len}"));
        }
        let mut bits = Vec::with_capacity(len);
        let dtype = entry.dtype.as_str();
        self.chunks(name, entry, |bytes| match dtype {
            "F16" => bits.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b)),
            ),
            "F32" => bits.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32_to_f16(f32::from_le_bytes(*b))),
            ),
            _ => {
                bits.extend(
                    bytes.as_chunks::<2>().0.iter().map(|b| {
                        f32_to_f16(f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                    }),
                )
            }
        })?;
        Ok(bits)
    }

    pub fn u8(&self, name: &str) -> Result<Vec<u8>, String> {
        let entry = self.entry(name)?;
        if entry.dtype != "U8" {
            return Err(format!("tensor {name} has dtype {}, not U8", entry.dtype));
        }
        self.raw(name, entry)
    }
}

/// Adds each tensor of one file's header: its dtype and byte range in the
/// file, checked against the file length.
fn parse_header(
    header: &[u8],
    (file, data_start, total): (usize, usize, usize),
    entries: &mut HashMap<String, Entry>,
) -> Result<(), String> {
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(header)
        .map_err(|e| format!("safetensors header is not JSON: {e}"))?;
    for (name, value) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = value["dtype"].as_str().unwrap_or_default().to_string();
        let offsets: Vec<usize> = value["data_offsets"]
            .as_array()
            .map(|o| {
                o.iter()
                    .filter_map(serde_json::Value::as_u64)
                    .filter_map(|d| usize::try_from(d).ok())
                    .collect()
            })
            .unwrap_or_default();
        let [start, end] = offsets[..] else {
            return Err(format!("tensor {name} has no data_offsets"));
        };
        // Checked: offsets near 2^64 wrapped past the length check.
        let end = data_start
            .checked_add(end)
            .filter(|end| start <= end - data_start && *end <= total)
            .ok_or_else(|| format!("tensor {name} points outside the file"))?;
        let start = data_start + start;
        entries.insert(
            name,
            Entry {
                dtype,
                file,
                start,
                end,
                matrix: None,
            },
        );
    }
    Ok(())
}

/// Positional read of the whole buffer; safe to call from several threads.
pub(crate) fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    read_exact_at(file, buf, offset)?;
    super::store::did_read(buf.len() as u64);
    Ok(())
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let read = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if read == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += read;
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
}

/// IEEE 754 single precision to half precision, including subnormals.
/// Rounds to the nearest f16, ties to even; out of range becomes infinity.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        // Infinity stays infinity; NaN stays a quiet NaN.
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        // Below exponent -10, rounding cannot reach the smallest f16 subnormal.
        if half_exponent < -10 {
            return sign;
        }
        let significand = mantissa | 0x80_0000;
        let discarded_bit_count = (14 - half_exponent) as u32;
        let retained_bits = significand >> discarded_bit_count;
        let remainder = significand & ((1 << discarded_bit_count) - 1);
        let midpoint = 1 << (discarded_bit_count - 1);
        return sign | round_ties_even(retained_bits, remainder, midpoint) as u16;
    }
    let retained_bits = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let remainder = mantissa & 0x1fff;
    // A carry out of the mantissa raises the exponent, which is the right result.
    sign | round_ties_even(retained_bits, remainder, 0x1000) as u16
}

fn round_ties_even(retained_bits: u32, remainder: u32, midpoint: u32) -> u32 {
    let round_up = remainder > midpoint || (remainder == midpoint && retained_bits & 1 == 1);
    retained_bits + u32::from(round_up)
}

pub fn f16_to_f32(half: u16) -> f32 {
    let sign = u32::from(half >> 15) << 31;
    let exponent = u32::from((half >> 10) & 0x1f);
    let mantissa = u32::from(half & 0x3ff);
    let bits = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: value is mantissa * 2^-24. Normalize it.
            let mut single_exponent = 127 - 15 + 1;
            let mut normalized_mantissa = mantissa;
            while normalized_mantissa & 0x400 == 0 {
                normalized_mantissa <<= 1;
                single_exponent -= 1;
            }
            sign | (single_exponent << 23) | ((normalized_mantissa & 0x3ff) << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod float_conversion_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempFile(std::path::PathBuf);

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_temp(bytes: &[u8]) -> TempFile {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("trit_tensors_test_{}_{id}.bin", std::process::id()));
        std::fs::write(&path, bytes).expect("write temp file");
        TempFile(path)
    }

    #[test]
    fn visit_q4_0_streams_aligned_chunks_and_checks_lengths() {
        // 60,000 blocks (> 1 MB chunk = 58,254 blocks) exercises multi-chunk reads.
        let blocks = 60_000usize;
        let len = blocks * Q4_0_BLOCK;
        let mut raw = vec![0u8; blocks * Q4_0_BYTES];
        for b in 0..blocks {
            let off = b * Q4_0_BYTES;
            raw[off..off + 2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
            raw[off + 2] = (b & 0xFF) as u8;
            raw[off + 17] = ((b >> 8) & 0xFF) as u8;
        }
        let tf = write_temp(&raw);
        let t = Tensors::open_gguf(
            &tf.0,
            vec![
                ("w.weight".to_string(), "Q4_0".to_string(), 0, raw.len()),
                ("bad_range.weight".to_string(), "Q4_0".to_string(), 18, 0),
                ("short.weight".to_string(), "Q4_0".to_string(), 0, 17),
                ("other.weight".to_string(), "F16".to_string(), 0, 64),
            ],
            Precision::Auto,
            Device::Cpu,
        )
        .expect("open gguf");
        assert!(t.is_native_q4_0("w.weight"));
        assert!(!t.is_native_q4_0("other.weight"));

        let mut seen = 0usize;
        t.visit_q4_0("w.weight", len, &mut |idx, blk| {
            assert_eq!(idx, seen);
            assert_eq!(blk, &raw[idx * Q4_0_BYTES..(idx + 1) * Q4_0_BYTES]);
            seen += 1;
        })
        .expect("visit q4_0");
        assert_eq!(seen, blocks);

        assert!(t.visit_q4_0("w.weight", len + 1, &mut |_, _| {}).is_err());
        assert!(t
            .visit_q4_0("w.weight", len + Q4_0_BLOCK, &mut |_, _| {})
            .is_err());
        assert!(t
            .visit_q4_0("bad_range.weight", 32, &mut |_, _| {})
            .is_err());
        assert!(t.visit_q4_0("short.weight", 32, &mut |_, _| {}).is_err());
        assert!(t.visit_q4_0("other.weight", 32, &mut |_, _| {}).is_err());
    }
}
