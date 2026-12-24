//! Precompiled signed Shader Model 6.4 DXIL bundle (`src/gpu/dxil.pack.z`).
//!
//! Built offline by `tools/dxil_pack.py` on Windows with Windows Kits `dxc.exe`
//! and `dxil.dll`. No Microsoft DLL ships with Trit. At runtime on DirectX 12,
//! any SM 6.4+ device loads the signed DXIL straight through
//! `ShaderModuleDescriptorPassthrough` with zero `dxcompiler.dll` dependency and
//! zero shader compile latency, including `dot4add_i8packed` and native f16.
//! Older devices or any rejected module fall back to wgpu's WGSL path.

#[cfg(any(windows, feature = "dxil-gen"))]
use crate::cpu::store::Sha256;
#[cfg(all(windows, not(feature = "dxil-gen")))]
use std::collections::HashMap;
#[cfg(all(windows, not(feature = "dxil-gen")))]
use std::sync::OnceLock;

#[cfg(any(windows, feature = "dxil-gen"))]
const MAGIC: &[u8; 8] = b"TRITDX01";

#[cfg(all(windows, not(feature = "dxil-gen")))]
static BUNDLE: &[u8] = include_bytes!("dxil.pack.z");

#[derive(Clone, Copy, Debug)]
pub(super) struct Dx12Caps {
    pub sm64: bool,
    pub native_f16: bool,
}

#[cfg(windows)]
pub(super) struct Entry {
    pub bytes: Vec<u8>,
    pub workgroup_size: [u32; 3],
}

/// Queries the D3D12 device directly for SM 6.4 (`dot4add_i8packed`) and native
/// 16-bit shader ops without probing or loading `dxcompiler.dll`.
pub(super) fn dx12_caps(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Option<Dx12Caps> {
    if adapter.get_info().backend != wgpu::Backend::Dx12 {
        return None;
    }
    #[cfg(windows)]
    {
        return Some(dx12_caps_win(device));
    }
    #[cfg(not(windows))]
    {
        let _ = device;
        Some(Dx12Caps {
            sm64: false,
            native_f16: false,
        })
    }
}

#[cfg(windows)]
fn dx12_caps_win(device: &wgpu::Device) -> Dx12Caps {
    use windows::Win32::Graphics::Direct3D12;
    // SAFETY: nothing here destroys or modifies the HAL device.
    let Some(hal_dev) = (unsafe { device.as_hal::<wgpu::hal::api::Dx12>() }) else {
        return Dx12Caps {
            sm64: false,
            native_f16: false,
        };
    };
    let mut sm = Direct3D12::D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: Direct3D12::D3D_SHADER_MODEL_6_4,
    };
    // SAFETY: `sm` matches `D3D12_FEATURE_SHADER_MODEL`.
    let sm64 = unsafe {
        hal_dev.raw_device().CheckFeatureSupport(
            Direct3D12::D3D12_FEATURE_SHADER_MODEL,
            <*mut _>::cast(&mut sm),
            std::mem::size_of_val(&sm) as u32,
        )
    }
    .is_ok()
        && sm.HighestShaderModel.0 >= Direct3D12::D3D_SHADER_MODEL_6_4.0;

    let mut opts4 = Direct3D12::D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
    // SAFETY: `opts4` matches `D3D12_FEATURE_D3D12_OPTIONS4`.
    let native_f16 = sm64
        && unsafe {
            hal_dev.raw_device().CheckFeatureSupport(
                Direct3D12::D3D12_FEATURE_D3D12_OPTIONS4,
                <*mut _>::cast(&mut opts4),
                std::mem::size_of_val(&opts4) as u32,
            )
        }
        .is_ok()
        && opts4.Native16BitShaderOpsSupported.as_bool();
    Dx12Caps { sm64, native_f16 }
}

/// Content key for one expanded WGSL shader entry, normalizing CRLF to LF so
/// checkouts on any OS hit the same precompiled blob.
#[cfg(any(windows, feature = "dxil-gen"))]
fn shader_key(expanded_wgsl: &str, entry: &str) -> [u8; 32] {
    let norm = expanded_wgsl.replace("\r\n", "\n");
    let is_f16 = norm.starts_with("enable f16;");
    let mut sha = Sha256::new();
    sha.update(b"trit-dxil-v1\0");
    sha.update(&[u8::from(is_f16)]);
    sha.update(entry.as_bytes());
    sha.update(&[0]);
    sha.update(norm.as_bytes());
    sha.finalize()
}

#[cfg(all(windows, not(feature = "dxil-gen")))]
fn parse_bundle(compressed: &[u8]) -> Option<HashMap<[u8; 32], Entry>> {
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(compressed).ok()?;
    if raw.len() < 44 || &raw[..8] != MAGIC {
        return None;
    }
    let count = u32::from_le_bytes(raw[40..44].try_into().ok()?) as usize;
    let mut map = HashMap::with_capacity(count);
    let mut pos = 44usize;
    for _ in 0..count {
        if pos + 48 > raw.len() {
            return None;
        }
        let key: [u8; 32] = raw[pos..pos + 32].try_into().ok()?;
        let wg = [
            u32::from_le_bytes(raw[pos + 32..pos + 36].try_into().ok()?),
            u32::from_le_bytes(raw[pos + 36..pos + 40].try_into().ok()?),
            u32::from_le_bytes(raw[pos + 40..pos + 44].try_into().ok()?),
        ];
        let len = u32::from_le_bytes(raw[pos + 44..pos + 48].try_into().ok()?) as usize;
        pos += 48;
        let end = pos.checked_add(len)?;
        if end > raw.len() || len < 20 || &raw[pos..pos + 4] != b"DXBC" {
            return None;
        }
        // Reject unsigned DXIL containers (zero digest in DXBC header).
        if raw[pos + 4..pos + 20].iter().all(|&b| b == 0) {
            return None;
        }
        map.insert(
            key,
            Entry {
                bytes: raw[pos..end].to_vec(),
                workgroup_size: wg,
            },
        );
        pos = end;
    }
    (pos == raw.len()).then_some(map)
}

#[cfg(all(windows, not(feature = "dxil-gen")))]
pub(super) fn bundle() -> Option<&'static HashMap<[u8; 32], Entry>> {
    static MAP: OnceLock<Option<HashMap<[u8; 32], Entry>>> = OnceLock::new();
    MAP.get_or_init(|| parse_bundle(BUNDLE)).as_ref()
}

#[cfg(all(windows, not(feature = "dxil-gen")))]
pub(super) fn lookup(expanded_wgsl: &str, entry: &str) -> Option<&'static Entry> {
    bundle()?.get(&shader_key(expanded_wgsl, entry))
}

#[cfg(all(windows, feature = "dxil-gen"))]
pub(super) fn lookup(_expanded_wgsl: &str, _entry: &str) -> Option<&'static Entry> {
    None
}

/// Lists `(key_hex, entry)` for every unique shader in `dxil_catalog()` without
/// requiring a GPU or DXC (used by `tools/dxil_pack.py --check-keys` in CI).
#[cfg(feature = "dxil-gen")]
pub(crate) fn list_keys() -> Vec<(String, &'static str)> {
    use std::collections::HashSet;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (entry, raw_src) in super::dxil_catalog() {
        let expanded = super::wgpu_imp::shader_source(&raw_src).replace("\r\n", "\n");
        let key = shader_key(&expanded, entry);
        if seen.insert(key) {
            let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
            out.push((hex, entry));
        }
    }
    out
}

/// Generates HLSL files and `manifest.tsv` for `tools/dxil_pack.py`.
#[cfg(feature = "dxil-gen")]
pub(crate) fn generate(out_dir: &std::path::Path) -> Result<(), String> {
    use naga::back::hlsl;
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    use std::collections::HashSet;
    use std::fmt::Write as _;
    use std::fs;

    let _ = MAGIC;
    let specs = super::dxil_catalog();
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut seen = HashSet::new();
    let mut manifest = String::new();
    let mut idx = 0usize;
    for (entry, raw_src) in specs {
        let expanded = super::wgpu_imp::shader_source(&raw_src).replace("\r\n", "\n");
        let key = shader_key(&expanded, entry);
        if !seen.insert(key) {
            continue;
        }
        let is_f16 = expanded.starts_with("enable f16;");
        let module = naga::front::wgsl::parse_str(&expanded)
            .map_err(|e| format!("parse {entry}: {e}"))?;
        let ep = module
            .entry_points
            .iter()
            .find(|e| e.stage == naga::ShaderStage::Compute && e.name == entry)
            .ok_or_else(|| format!("entry `{entry}` not found"))?;
        let wg = ep.workgroup_size;

        let mut caps = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        if is_f16 {
            caps |= Capabilities::SHADER_FLOAT16;
        }
        let info = Validator::new(ValidationFlags::all(), caps)
            .validate(&module)
            .map_err(|e| format!("validate {entry}: {e}"))?;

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
                return Err(format!("{entry}: group {} unsupported", rb.group));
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
                _ => return Err(format!("{entry}: unsupported binding space")),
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
            shader_model: hlsl::ShaderModel::V6_4,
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
            .map_err(|e| format!("write HLSL {entry}: {e:?}"))?;
        let hlsl_entry = refl
            .entry_point_names
            .pop()
            .ok_or("missing HLSL entry point")?
            .map_err(|e| format!("HLSL entry {entry}: {e}"))?;
        let name = format!("{idx:03}_{entry}.hlsl");
        fs::write(out_dir.join(&name), hlsl_src).map_err(|e| e.to_string())?;
        let key_hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
        writeln!(
            manifest,
            "{key_hex}\t{hlsl_entry}\t{}\t{}\t{}\t{}\t{name}",
            u8::from(is_f16),
            wg[0],
            wg[1],
            wg[2]
        )
        .unwrap();
        idx += 1;
    }
    fs::write(out_dir.join("manifest.tsv"), manifest).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(all(test, windows, not(feature = "dxil-gen")))]
mod tests {
    use super::*;

    #[test]
    fn bundle_is_valid_and_signed() {
        let map = bundle().expect("dxil.pack.z failed to decompress or validate");
        assert!(map.len() >= 50, "expected >= 50 shaders, got {}", map.len());
    }
}
