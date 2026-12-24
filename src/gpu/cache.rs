//! Validated on-disk GPU shader and pipeline cache, plus parallel DX12
//! shader compilation (FXC or one `IDxcCompiler3` per thread for DXC).
//!
//! Files follow the integrity rules of `src/cpu/store.rs`: magic bytes,
//! versioned key (adapter, driver, compiler, flags, source hash), byte length
//! cap, trailing SHA-256 over the whole record, and atomic temp-file writes
//! with `create_new`. Any missing, damaged, truncated, or mismatched file is
//! ignored and rebuilt.

use crate::cpu::store::Sha256;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC: &[u8; 8] = b"TRITPC01";
/// Magic (8) + key (32) + meta `[u32; 3]` (12) + payload len (8).
const HEADER_LEN: usize = 60;
const TRAILER_LEN: usize = 32;
/// Reject oversized cache files so a hostile or corrupted file cannot exhaust RAM.
const MAX_CACHE_BYTES: usize = 64 << 20;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
pub(super) enum Dx12Backend {
    Fxc,
    Dxc {
        major: u32,
        minor: u32,
        sm: naga::back::hlsl::ShaderModel,
    },
}

impl Dx12Backend {
    pub(super) fn supports_sm64(self) -> bool {
        matches!(self, Self::Dxc { sm, .. } if sm >= naga::back::hlsl::ShaderModel::V6_4)
    }

    #[cfg(windows)]
    fn tag(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        match self {
            Self::Fxc => out[0] = 1,
            Self::Dxc { major, minor, sm } => {
                out[0] = 2;
                out[1] = sm as u8;
                out[4..8].copy_from_slice(&major.to_le_bytes());
                out[8..12].copy_from_slice(&minor.to_le_bytes());
            }
        }
        out
    }
}

fn cache_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")));
    base.map(|b| b.join("trit").join("gpu-cache"))
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn record_path(dir: &Path, prefix: &str, key: &[u8; 32]) -> PathBuf {
    dir.join(format!("{prefix}-{}.bin", hex(&key[..16])))
}

/// Loads and validates one cache record. Returns `(meta, payload)` iff magic,
/// key, bounds, and SHA-256 trailer all match.
fn load_record(dir: &Path, prefix: &str, key: &[u8; 32]) -> Option<([u32; 3], Vec<u8>)> {
    let path = record_path(dir, prefix, key);
    let mut file = File::open(path).ok()?;
    let file_len = usize::try_from(file.metadata().ok()?.len()).ok()?;
    if !(HEADER_LEN + TRAILER_LEN..=HEADER_LEN + MAX_CACHE_BYTES + TRAILER_LEN).contains(&file_len)
    {
        return None;
    }
    let mut buf = vec![0u8; file_len];
    file.read_exact(&mut buf).ok()?;
    let split = file_len - TRAILER_LEN;
    let body = &buf[..split];
    let want_sha = &buf[split..];
    let mut sha = Sha256::new();
    sha.update(body);
    if sha.finalize().as_slice() != want_sha {
        return None;
    }
    if &body[..8] != MAGIC || &body[8..40] != key {
        return None;
    }
    let meta = [
        u32::from_le_bytes(body[40..44].try_into().ok()?),
        u32::from_le_bytes(body[44..48].try_into().ok()?),
        u32::from_le_bytes(body[48..52].try_into().ok()?),
    ];
    let payload_len = usize::try_from(u64::from_le_bytes(body[52..60].try_into().ok()?)).ok()?;
    if payload_len > MAX_CACHE_BYTES || HEADER_LEN.checked_add(payload_len)? != split {
        return None;
    }
    Some((meta, body[HEADER_LEN..split].to_vec()))
}

fn save_record(dir: &Path, prefix: &str, key: &[u8; 32], meta: [u32; 3], payload: &[u8]) {
    if payload.len() > MAX_CACHE_BYTES || fs::create_dir_all(dir).is_err() {
        return;
    }
    let target = record_path(dir, prefix, key);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        "{prefix}-{}.{}.{seq}.tmp",
        hex(&key[..8]),
        std::process::id()
    ));
    let mut header = [0u8; HEADER_LEN];
    header[..8].copy_from_slice(MAGIC);
    header[8..40].copy_from_slice(key);
    header[40..44].copy_from_slice(&meta[0].to_le_bytes());
    header[44..48].copy_from_slice(&meta[1].to_le_bytes());
    header[48..52].copy_from_slice(&meta[2].to_le_bytes());
    header[52..60].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    let mut sha = Sha256::new();
    sha.update(&header);
    sha.update(payload);
    let digest = sha.finalize();
    let write = || -> std::io::Result<()> {
        let mut file = File::options().write(true).create_new(true).open(&tmp)?;
        file.write_all(&header)?;
        file.write_all(payload)?;
        file.write_all(&digest)?;
        file.sync_all()?;
        drop(file);
        // On Windows, `rename` replaces an existing file only via ReplaceFile,
        // so fall back to removing the target if rename fails on an existing file.
        if fs::rename(&tmp, &target).is_err() {
            let _ = fs::remove_file(&target);
            fs::rename(&tmp, &target)?;
        }
        Ok(())
    };
    if write().is_err() {
        let _ = fs::remove_file(&tmp);
    }
}

fn vulkan_key(info: &wgpu::AdapterInfo, shader_f16: bool, fast_int8_dot: bool) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(b"trit-vk-pcache-v1");
    sha.update(env!("CARGO_PKG_VERSION").as_bytes());
    sha.update(&info.vendor.to_le_bytes());
    sha.update(&info.device.to_le_bytes());
    sha.update(info.driver.as_bytes());
    sha.update(info.driver_info.as_bytes());
    sha.update(&[u8::from(shader_f16), u8::from(fast_int8_dot)]);
    sha.finalize()
}

pub(super) fn load_vulkan_cache(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    shader_f16: bool,
    fast_int8_dot: bool,
) -> (wgpu::PipelineCache, [u8; 32]) {
    let key = vulkan_key(info, shader_f16, fast_int8_dot);
    let data = cache_dir()
        .and_then(|dir| load_record(&dir, "vk", &key))
        .map(|(_, bytes)| bytes);
    let desc = wgpu::PipelineCacheDescriptor {
        label: Some("trit-vk-pcache"),
        data: data.as_deref(),
        fallback: true,
    };
    // SAFETY: `load_record` verified magic, key, bounds, and SHA-256, and
    // `fallback: true` handles driver version mismatches safely.
    let cache = unsafe { device.create_pipeline_cache(&desc) };
    (cache, key)
}

pub(super) fn save_vulkan_cache(cache: &wgpu::PipelineCache, key: &[u8; 32]) {
    let Some(dir) = cache_dir() else { return };
    if let Some(data) = cache.get_data() {
        if !data.is_empty() {
            save_record(&dir, "vk", key, [0; 3], &data);
        }
    }
}

/// Probes whether wgpu selected DXC or FXC on DX12, and if DXC, returns the
/// effective Shader Model `min(device_sm, dxc_sm)`.
pub(super) fn dx12_backend(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Option<Dx12Backend> {
    if adapter.get_info().backend != wgpu::Backend::Dx12 {
        return None;
    }
    #[cfg(windows)]
    {
        return Some(dx12_backend_win(adapter, device));
    }
    #[cfg(not(windows))]
    {
        let _ = device;
        Some(Dx12Backend::Fxc)
    }
}

#[cfg(windows)]
fn dx12_backend_win(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Dx12Backend {
    use naga::back::hlsl::ShaderModel;
    use windows::core::{s, w, Interface, GUID, HRESULT};
    use windows::Win32::Graphics::Direct3D::Dxc;
    use windows::Win32::Graphics::Direct3D12;
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

    // FXC caps wgpu's DX12 shader model at 5.1, where `SHADER_INT64` and `SHADER_F16`
    // are both unavailable. Require at least one so we know wgpu selected DXC.
    let features = adapter.features();
    if !features.intersects(wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_F16) {
        return Dx12Backend::Fxc;
    }
    // SAFETY: `GetModuleHandleW` does not modify refcounts and checks whether wgpu
    // already loaded `dxcompiler.dll` into this process.
    let Ok(module) = (unsafe { GetModuleHandleW(w!("dxcompiler.dll")) }) else {
        return Dx12Backend::Fxc;
    };
    type DxcCreateInstanceFn = unsafe extern "system" fn(
        rclsid: *const GUID,
        riid: *const GUID,
        ppv: *mut *mut core::ffi::c_void,
    ) -> HRESULT;
    // SAFETY: `module` stays loaded for the lifetime of the DX12 wgpu instance.
    let Some((major, minor)) = (unsafe {
        let sym = GetProcAddress(module, s!("DxcCreateInstance"));
        sym.and_then(|sym| {
            let create: DxcCreateInstanceFn = std::mem::transmute(sym);
            let mut compiler: Option<Dxc::IDxcCompiler3> = None;
            create(
                &Dxc::CLSID_DxcCompiler,
                &Dxc::IDxcCompiler3::IID,
                <*mut _>::cast(&mut compiler),
            )
            .ok()
            .ok()?;
            let info = compiler?.cast::<Dxc::IDxcVersionInfo>().ok()?;
            let (mut major, mut minor) = (0u32, 0u32);
            info.GetVersion(&mut major, &mut minor).ok()?;
            Some((major, minor))
        })
    }) else {
        return Dx12Backend::Fxc;
    };
    let dxc_sm = if major > 1 {
        ShaderModel::V6_9
    } else {
        match minor {
            0 => ShaderModel::V6_0,
            1 => ShaderModel::V6_1,
            2 => ShaderModel::V6_2,
            3 => ShaderModel::V6_3,
            4 => ShaderModel::V6_4,
            5 => ShaderModel::V6_5,
            6 => ShaderModel::V6_6,
            7 => ShaderModel::V6_7,
            8 => ShaderModel::V6_8,
            _ => ShaderModel::V6_9,
        }
    };
    // SAFETY: nothing here destroys or modifies the HAL device.
    let Some(hal_dev) = (unsafe { device.as_hal::<wgpu::hal::api::Dx12>() }) else {
        return Dx12Backend::Fxc;
    };
    let levels = [
        (Direct3D12::D3D_SHADER_MODEL_6_9, ShaderModel::V6_9),
        (Direct3D12::D3D_SHADER_MODEL_6_8, ShaderModel::V6_8),
        (Direct3D12::D3D_SHADER_MODEL_6_7, ShaderModel::V6_7),
        (Direct3D12::D3D_SHADER_MODEL_6_6, ShaderModel::V6_6),
        (Direct3D12::D3D_SHADER_MODEL_6_5, ShaderModel::V6_5),
        (Direct3D12::D3D_SHADER_MODEL_6_4, ShaderModel::V6_4),
        (Direct3D12::D3D_SHADER_MODEL_6_3, ShaderModel::V6_3),
        (Direct3D12::D3D_SHADER_MODEL_6_2, ShaderModel::V6_2),
        (Direct3D12::D3D_SHADER_MODEL_6_1, ShaderModel::V6_1),
        (Direct3D12::D3D_SHADER_MODEL_6_0, ShaderModel::V6_0),
    ];
    let mut dev_sm = None;
    for (raw, _sm) in levels {
        let mut data = Direct3D12::D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: raw,
        };
        // SAFETY: `data` matches `D3D12_FEATURE_SHADER_MODEL`.
        let hr = unsafe {
            hal_dev.raw_device().CheckFeatureSupport(
                Direct3D12::D3D12_FEATURE_SHADER_MODEL,
                <*mut _>::cast(&mut data),
                std::mem::size_of_val(&data) as u32,
            )
        };
        if hr.is_ok() {
            dev_sm = levels
                .iter()
                .find(|(d, _)| *d == data.HighestShaderModel)
                .map(|(_, s)| *s);
            break;
        }
    }
    match dev_sm {
        Some(dev_sm) => Dx12Backend::Dxc {
            major,
            minor,
            sm: if (dev_sm as u8) < (dxc_sm as u8) {
                dev_sm
            } else {
                dxc_sm
            },
        },
        None => Dx12Backend::Fxc,
    }
}

#[cfg(windows)]
pub(super) struct Dx12Bytecode {
    pub bytes: Vec<u8>,
    pub workgroup_size: [u32; 3],
    pub cached: bool,
}

#[cfg(windows)]
fn dx12_shader_key(
    backend: Dx12Backend,
    shader_f16: bool,
    entry: &str,
    source: &str,
) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(b"trit-dx12-shader-v1");
    sha.update(&backend.tag());
    sha.update(&[u8::from(shader_f16)]);
    sha.update(entry.as_bytes());
    sha.update(&[0]);
    sha.update(source.as_bytes());
    sha.finalize()
}

/// Checks the disk cache for each expanded WGSL shader in `items` and compiles
/// all misses in parallel (one `IDxcCompiler3` per thread for DXC, concurrent
/// `D3DCompile` for FXC). Returns `None` per slot on any failure so the caller
/// falls back seamlessly to `wgpu`'s standard WGSL path.
#[cfg(windows)]
pub(super) fn compile_dx12_batch(
    backend: Dx12Backend,
    shader_f16: bool,
    items: &[(&str, &str)], // (expanded_wgsl, entry)
) -> Vec<Option<Dx12Bytecode>> {
    let dir = cache_dir();
    let keys: Vec<[u8; 32]> = items
        .iter()
        .map(|(source, entry)| dx12_shader_key(backend, shader_f16, entry, source))
        .collect();
    let mut out: Vec<Option<Dx12Bytecode>> = keys
        .iter()
        .map(|key| {
            let (meta, bytes) = load_record(dir.as_deref()?, "dx12", key)?;
            Some(Dx12Bytecode {
                bytes,
                workgroup_size: meta,
                cached: true,
            })
        })
        .collect();
    let misses: Vec<usize> = out
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| slot.is_none().then_some(i))
        .collect();
    if misses.is_empty() {
        return out;
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8)
        .min(misses.len());
    let per_thread = misses.len().div_ceil(threads);
    let mut compiled = vec![None::<(Vec<u8>, [u32; 3])>; misses.len()];
    std::thread::scope(|scope| {
        for (miss_chunk, dst_chunk) in misses
            .chunks(per_thread)
            .zip(compiled.chunks_mut(per_thread))
        {
            let dir = dir.as_deref();
            let keys = &keys;
            scope.spawn(move || {
                // One compiler instance per worker thread: `IDxcCompiler3` is not thread-safe.
                let mut dxc = match backend {
                    Dx12Backend::Dxc { .. } => ThreadDxc::new().ok(),
                    Dx12Backend::Fxc => None,
                };
                let fxc = match backend {
                    Dx12Backend::Fxc => ThreadFxc::new().ok(),
                    Dx12Backend::Dxc { .. } => None,
                };
                for (&idx, dst) in miss_chunk.iter().zip(dst_chunk.iter_mut()) {
                    let (source, entry) = items[idx];
                    let res = compile_one_dx12(
                        backend,
                        shader_f16,
                        source,
                        entry,
                        dxc.as_mut(),
                        fxc.as_ref(),
                    );
                    if let Ok((bytes, wg)) = res {
                        if let Some(dir) = dir {
                            save_record(dir, "dx12", &keys[idx], wg, &bytes);
                        }
                        *dst = Some((bytes, wg));
                    }
                }
            });
        }
    });
    for (idx, res) in misses.into_iter().zip(compiled) {
        if let Some((bytes, workgroup_size)) = res {
            out[idx] = Some(Dx12Bytecode {
                bytes,
                workgroup_size,
                cached: false,
            });
        }
    }
    out
}

#[cfg(windows)]
fn wgsl_to_hlsl(
    source: &str,
    entry: &str,
    shader_model: naga::back::hlsl::ShaderModel,
    shader_f16: bool,
) -> Result<(String, String, [u32; 3]), String> {
    use naga::back::hlsl;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.to_string())?;
    let ep = module
        .entry_points
        .iter()
        .find(|e| e.stage == naga::ShaderStage::Compute && e.name == entry)
        .ok_or_else(|| format!("entry point `{entry}` not found"))?;
    let wg = ep.workgroup_size;

    let mut caps = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
    if shader_f16 {
        caps |= Capabilities::SHADER_FLOAT16;
    }
    let info = Validator::new(ValidationFlags::all(), caps)
        .validate(&module)
        .map_err(|e| e.to_string())?;

    // Match `wgpu-hal` DX12 root signature register allocation for `@group(0)`:
    // sequential SRV (`t`), UAV (`u`), and CBV (`b`) registers in binding order.
    let mut vars: Vec<_> = module
        .global_variables
        .iter()
        .filter_map(|(_, var)| var.binding.map(|rb| (rb, var.space)))
        .collect();
    vars.sort_by_key(|(rb, _)| (rb.group, rb.binding));
    let mut binding_map = hlsl::BindingMap::default();
    let (mut srv, mut uav, mut cbv) = (0u32, 0u32, 0u32);
    for (rb, space) in vars {
        if rb.group != 0 {
            return Err("passthrough cache supports group 0 only".into());
        }
        let register = match space {
            naga::AddressSpace::Uniform => {
                let r = cbv;
                cbv += 1;
                r
            }
            naga::AddressSpace::Storage { access }
                if !access.contains(naga::StorageAccess::STORE) =>
            {
                let r = srv;
                srv += 1;
                r
            }
            naga::AddressSpace::Storage { .. } => {
                let r = uav;
                uav += 1;
                r
            }
            _ => return Err("unsupported binding address space".into()),
        };
        binding_map.insert(
            rb,
            hlsl::BindTarget {
                register,
                ..hlsl::BindTarget::default()
            },
        );
    }

    let options = hlsl::Options {
        shader_model,
        binding_map,
        fake_missing_bindings: false,
        special_constants_binding: None,
        immediates_target: None,
        sampler_heap_target: Default::default(),
        sampler_buffer_binding_map: Default::default(),
        dynamic_storage_buffer_offsets_targets: Default::default(),
        external_texture_binding_map: Default::default(),
        zero_initialize_workgroup_memory: false,
        restrict_indexing: true,
        force_loop_bounding: false,
        task_dispatch_limits: None,
        mesh_shader_primitive_indices_clamp: true,
        ray_query_initialization_tracking: true,
    };
    let pipe_opts = hlsl::PipelineOptions {
        entry_point: Some((naga::ShaderStage::Compute, entry.to_string())),
    };
    let mut hlsl_src = String::new();
    let mut writer = hlsl::Writer::new(&mut hlsl_src, &options, &pipe_opts);
    let mut refl = writer
        .write(&module, &info, None)
        .map_err(|e| format!("{e:?}"))?;
    let hlsl_entry = refl
        .entry_point_names
        .pop()
        .ok_or("missing HLSL entry point")?
        .map_err(|e| format!("{e}"))?;
    Ok((hlsl_src, hlsl_entry, wg))
}

#[cfg(windows)]
fn compile_one_dx12(
    backend: Dx12Backend,
    shader_f16: bool,
    source: &str,
    entry: &str,
    dxc: Option<&mut ThreadDxc>,
    fxc: Option<&ThreadFxc>,
) -> Result<(Vec<u8>, [u32; 3]), String> {
    let sm = match backend {
        Dx12Backend::Fxc => naga::back::hlsl::ShaderModel::V5_1,
        Dx12Backend::Dxc { sm, .. } => sm,
    };
    let (hlsl_src, hlsl_entry, wg) = wgsl_to_hlsl(source, entry, sm, shader_f16)?;
    let target = format!("cs_{}", sm.to_str());
    let bytes = match backend {
        Dx12Backend::Dxc { .. } => {
            dxc.ok_or("DXC unavailable")?
                .compile(&hlsl_src, &hlsl_entry, &target, shader_f16)?
        }
        Dx12Backend::Fxc => fxc
            .ok_or("FXC unavailable")?
            .compile(&hlsl_src, &hlsl_entry, &target)?,
    };
    Ok((bytes, wg))
}

#[cfg(windows)]
struct ThreadDxc(windows::Win32::Graphics::Direct3D::Dxc::IDxcCompiler3);

#[cfg(windows)]
impl ThreadDxc {
    fn new() -> Result<Self, String> {
        use windows::core::{s, w, Interface, GUID, HRESULT};
        use windows::Win32::Graphics::Direct3D::Dxc;
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

        type DxcCreateInstanceFn = unsafe extern "system" fn(
            rclsid: *const GUID,
            riid: *const GUID,
            ppv: *mut *mut core::ffi::c_void,
        ) -> HRESULT;
        // SAFETY: `dxcompiler.dll` stays loaded for the lifetime of the DX12 wgpu instance;
        // each thread creates its own `IDxcCompiler3` instance.
        unsafe {
            let module = GetModuleHandleW(w!("dxcompiler.dll")).map_err(|e| e.to_string())?;
            let sym = GetProcAddress(module, s!("DxcCreateInstance")).ok_or("no DXC export")?;
            let create: DxcCreateInstanceFn = std::mem::transmute(sym);
            let mut compiler: Option<Dxc::IDxcCompiler3> = None;
            create(
                &Dxc::CLSID_DxcCompiler,
                &Dxc::IDxcCompiler3::IID,
                <*mut _>::cast(&mut compiler),
            )
            .ok()
            .map_err(|e| e.to_string())?;
            Ok(Self(compiler.ok_or("DXC returned null")?))
        }
    }

    fn compile(
        &mut self,
        source: &str,
        entry: &str,
        target: &str,
        shader_f16: bool,
    ) -> Result<Vec<u8>, String> {
        use windows::core::{w, PCWSTR};
        use windows::Win32::Graphics::Direct3D::Dxc;

        let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
        let ep = wide(entry);
        let tgt = wide(target);
        let mut args: Vec<PCWSTR> = vec![
            w!("-E"),
            PCWSTR(ep.as_ptr()),
            w!("-T"),
            PCWSTR(tgt.as_ptr()),
            w!("-HV"),
            w!("2018"),
            w!("-no-warnings"),
            Dxc::DXC_ARG_ENABLE_STRICTNESS,
        ];
        if shader_f16 {
            args.push(w!("-enable-16bit-types"));
        }
        let buf = Dxc::DxcBuffer {
            Ptr: source.as_ptr().cast(),
            Size: source.len(),
            Encoding: Dxc::DXC_CP_UTF8.0,
        };
        // SAFETY: `source`, `ep`, `tgt`, and `args` outlive the synchronous `Compile` call.
        let res: Dxc::IDxcResult = unsafe { self.0.Compile(&buf, Some(&args), None) }
            .map_err(|e| e.to_string())?;
        // SAFETY: checking error output length and reading bytes from `IDxcResult`.
        unsafe {
            let mut errs: Option<Dxc::IDxcBlobUtf8> = None;
            if res
                .GetOutput::<Dxc::IDxcBlobUtf8>(
                    Dxc::DXC_OUT_ERRORS,
                    &mut None,
                    <*mut _>::cast(&mut errs),
                )
                .is_ok()
            {
                if let Some(errs) = errs {
                    if errs.GetStringLength() != 0 {
                        return Err("DXC compile error".into());
                    }
                }
            }
            let mut obj: Option<Dxc::IDxcBlob> = None;
            res.GetOutput::<Dxc::IDxcBlob>(
                Dxc::DXC_OUT_OBJECT,
                &mut None,
                <*mut _>::cast(&mut obj),
            )
            .map_err(|e| e.to_string())?;
            let obj = obj.ok_or("DXC returned no object")?;
            let slice = core::slice::from_raw_parts(
                obj.GetBufferPointer().cast::<u8>(),
                obj.GetBufferSize(),
            );
            Ok(slice.to_vec())
        }
    }
}

#[cfg(windows)]
type D3DCompileFn = unsafe extern "system" fn(
    psrcdata: *const core::ffi::c_void,
    srcdatasize: usize,
    psourcename: windows::core::PCSTR,
    pdefines: *const windows::Win32::Graphics::Direct3D::D3D_SHADER_MACRO,
    pinclude: *mut core::ffi::c_void,
    pentrypoint: windows::core::PCSTR,
    ptarget: windows::core::PCSTR,
    flags1: u32,
    flags2: u32,
    ppcode: *mut *mut core::ffi::c_void,
    pperrormsgs: *mut *mut core::ffi::c_void,
) -> windows::core::HRESULT;

#[cfg(windows)]
struct ThreadFxc(D3DCompileFn);

#[cfg(windows)]
impl ThreadFxc {
    fn new() -> Result<Self, String> {
        use windows::core::{s, w};
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

        // SAFETY: `d3dcompiler_47.dll` stays loaded for the lifetime of the FXC wgpu instance.
        unsafe {
            let module = GetModuleHandleW(w!("d3dcompiler_47.dll")).map_err(|e| e.to_string())?;
            let sym = GetProcAddress(module, s!("D3DCompile")).ok_or("no D3DCompile")?;
            Ok(Self(std::mem::transmute::<_, D3DCompileFn>(sym)))
        }
    }

    fn compile(&self, source: &str, entry: &str, target: &str) -> Result<Vec<u8>, String> {
        use std::ffi::CString;
        use windows::core::PCSTR;
        use windows::Win32::Graphics::Direct3D::{Fxc, ID3DBlob};

        let ep = CString::new(entry).map_err(|e| e.to_string())?;
        let tgt = CString::new(target).map_err(|e| e.to_string())?;
        let mut code: Option<ID3DBlob> = None;
        let mut err: Option<ID3DBlob> = None;
        // SAFETY: `D3DCompile` is thread-safe when `pinclude` is null.
        let hr = unsafe {
            (self.0)(
                source.as_ptr().cast(),
                source.len(),
                PCSTR::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                PCSTR(ep.as_ptr().cast()),
                PCSTR(tgt.as_ptr().cast()),
                Fxc::D3DCOMPILE_ENABLE_STRICTNESS,
                0,
                <*mut _>::cast(&mut code),
                <*mut _>::cast(&mut err),
            )
        };
        hr.ok().map_err(|e| e.to_string())?;
        let blob = code.ok_or("FXC returned no bytecode")?;
        // SAFETY: valid COM blob returned by `D3DCompile`.
        let slice = unsafe {
            core::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        Ok(slice.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "trit-pcache-test-{name}-{}-{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn disk_cache_rejects_corruption_truncation_wrong_key_and_oversize() {
        let dir = temp_dir("integrity");
        let key = [0x42u8; 32];
        let payload = b"hello dxil pipeline cache".to_vec();
        save_record(&dir, "dx12", &key, [16, 16, 1], &payload);

        // Valid round-trip.
        assert_eq!(
            load_record(&dir, "dx12", &key),
            Some(([16, 16, 1], payload.clone()))
        );
        // Wrong key is ignored.
        let mut wrong = key;
        wrong[0] ^= 1;
        assert_eq!(load_record(&dir, "dx12", &wrong), None);

        // Flip one payload byte: SHA-256 catches it.
        let path = record_path(&dir, "dx12", &key);
        let mut bytes = fs::read(&path).unwrap();
        bytes[HEADER_LEN] ^= 0x80;
        fs::write(&path, &bytes).unwrap();
        assert_eq!(load_record(&dir, "dx12", &key), None);

        // Truncated file is ignored.
        fs::write(&path, &bytes[..HEADER_LEN - 1]).unwrap();
        assert_eq!(load_record(&dir, "dx12", &key), None);

        // Oversized payload header is rejected even with valid hash.
        let mut bad_hdr = [0u8; HEADER_LEN];
        bad_hdr[..8].copy_from_slice(MAGIC);
        bad_hdr[8..40].copy_from_slice(&key);
        bad_hdr[52..60].copy_from_slice(&((MAX_CACHE_BYTES + 1) as u64).to_le_bytes());
        let mut sha = Sha256::new();
        sha.update(&bad_hdr);
        let digest = sha.finalize();
        let mut hostile = bad_hdr.to_vec();
        hostile.extend_from_slice(&digest);
        fs::write(&path, &hostile).unwrap();
        assert_eq!(load_record(&dir, "dx12", &key), None);

        let _ = fs::remove_dir_all(&dir);
    }
}
