//! Validated on-disk Vulkan `wgpu::PipelineCache`.
//!
//! DirectX 12 shaders ship precompiled as signed SM 6.4 DXIL in
//! `src/gpu/dxil.pack.z` (`src/gpu/dxil.rs`), so no DX12 disk cache is needed.
//!
//! Integrity follows `src/cpu/store.rs`: magic bytes, versioned key (package,
//! wgpu, adapter, driver, feature flags), byte cap, trailing SHA-256, and
//! atomic `create_new` temp-file replacement. Respects `TRIT_CACHE=0`,
//! `--no-cache`, and `LoadOptions::cache = false`, and deletes stale cache
//! files so only the active key remains on disk.

use crate::cpu::store::{cache_enabled, Sha256};
use parking_lot::Mutex;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const MAGIC: &[u8; 8] = b"TRITPC02";
/// Magic (8) + key (32) + payload len (8).
const HEADER_LEN: usize = 48;
const TRAILER_LEN: usize = 32;
/// Reject oversized cache files so a damaged file cannot exhaust host RAM.
const MAX_CACHE_BYTES: usize = 64 << 20;
/// Checked against `Cargo.lock` by `tools/lint.py`.
const WGPU_VERSION: &str = "30.0.1";

static ALLOW_CACHE: AtomicBool = AtomicBool::new(true);
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
/// `(key, payload_sha256)` already on disk so warm loads do not rewrite the file.
static ON_DISK: Mutex<Option<([u8; 32], [u8; 32])>> = Mutex::new(None);

fn digest_of(bytes: &[u8]) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(bytes);
    sha.finalize()
}

pub(super) fn set_allowed(allowed: bool) {
    ALLOW_CACHE.store(allowed, Ordering::Relaxed);
}

fn enabled() -> bool {
    cache_enabled(ALLOW_CACHE.load(Ordering::Relaxed))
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

fn record_name(key: &[u8; 32]) -> String {
    format!("vk-{}.bin", hex(&key[..16]))
}

fn load_record(dir: &Path, key: &[u8; 32]) -> Option<Vec<u8>> {
    let mut file = File::open(dir.join(record_name(key))).ok()?;
    let file_len = usize::try_from(file.metadata().ok()?.len()).ok()?;
    if !(HEADER_LEN + TRAILER_LEN..=HEADER_LEN + MAX_CACHE_BYTES + TRAILER_LEN).contains(&file_len)
    {
        return None;
    }
    let mut buf = vec![0u8; file_len];
    file.read_exact(&mut buf).ok()?;
    let split = file_len - TRAILER_LEN;
    let body = &buf[..split];
    let mut sha = Sha256::new();
    sha.update(body);
    if sha.finalize().as_slice() != &buf[split..] {
        return None;
    }
    if &body[..8] != MAGIC || &body[8..40] != key {
        return None;
    }
    let payload_len = usize::try_from(u64::from_le_bytes(body[40..48].try_into().ok()?)).ok()?;
    if payload_len > MAX_CACHE_BYTES || HEADER_LEN.checked_add(payload_len)? != split {
        return None;
    }
    Some(body[HEADER_LEN..split].to_vec())
}

fn save_record(dir: &Path, key: &[u8; 32], payload: &[u8]) -> bool {
    if payload.len() > MAX_CACHE_BYTES || fs::create_dir_all(dir).is_err() {
        return false;
    }
    let keep = record_name(key);
    let target = dir.join(&keep);
    let tmp = dir.join(format!(
        "vk-{}.{}.{}.tmp",
        hex(&key[..8]),
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let mut header = [0u8; HEADER_LEN];
    header[..8].copy_from_slice(MAGIC);
    header[8..40].copy_from_slice(key);
    header[40..48].copy_from_slice(&(payload.len() as u64).to_le_bytes());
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
        if fs::rename(&tmp, &target).is_err() {
            let _ = fs::remove_file(&target);
            fs::rename(&tmp, &target)?;
        }
        Ok(())
    };
    if write().is_err() {
        let _ = fs::remove_file(&tmp);
        return false;
    }
    prune_dir(dir, &keep);
    true
}

/// Keeps only `keep` and removes stale Vulkan, old DX12, and orphaned temp files.
/// Leaves recent `.tmp` files alone so a concurrent process finishing a write is undisturbed.
fn prune_dir(dir: &Path, keep: &str) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name == keep {
            continue;
        }
        let ours = name.starts_with("vk-") || name.starts_with("dx12-");
        if !ours {
            continue;
        }
        if name.ends_with(".bin") {
            let _ = fs::remove_file(entry.path());
        } else if name.ends_with(".tmp") {
            let old = entry
                .metadata()
                .and_then(|m| m.modified())
                .and_then(|t| t.elapsed().map_err(|e| std::io::Error::other(e)))
                .is_ok_and(|age| age.as_secs() >= 60);
            if old {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

fn vulkan_key(info: &wgpu::AdapterInfo, shader_f16: bool, fast_int8_dot: bool) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(b"trit-vk-pcache-v2");
    sha.update(env!("CARGO_PKG_VERSION").as_bytes());
    sha.update(&[0]);
    sha.update(WGPU_VERSION.as_bytes());
    sha.update(&[0]);
    sha.update(&info.vendor.to_le_bytes());
    sha.update(&info.device.to_le_bytes());
    sha.update(info.driver.as_bytes());
    sha.update(&[0]);
    sha.update(info.driver_info.as_bytes());
    sha.update(&[u8::from(shader_f16), u8::from(fast_int8_dot)]);
    sha.finalize()
}

pub(super) fn load_vulkan_cache(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    shader_f16: bool,
    fast_int8_dot: bool,
) -> Option<(wgpu::PipelineCache, [u8; 32])> {
    if !enabled() {
        return None;
    }
    let key = vulkan_key(info, shader_f16, fast_int8_dot);
    let data = cache_dir().and_then(|dir| load_record(&dir, &key));
    if let Some(bytes) = &data {
        *ON_DISK.lock() = Some((key, digest_of(bytes)));
    }
    let desc = wgpu::PipelineCacheDescriptor {
        label: Some("trit-vk-pcache"),
        data: data.as_deref(),
        fallback: true,
    };
    // SAFETY: `load_record` verified magic, versioned key, size cap, and SHA-256;
    // `fallback: true` handles driver-side cache invalidation safely.
    let cache = unsafe { device.create_pipeline_cache(&desc) };
    Some((cache, key))
}

fn save_if_changed(
    dir: &Path,
    key: &[u8; 32],
    payload: &[u8],
    last: &mut Option<([u8; 32], [u8; 32])>,
) -> bool {
    let hash = digest_of(payload);
    if last.as_ref() == Some(&(*key, hash)) {
        return false;
    }
    if save_record(dir, key, payload) {
        *last = Some((*key, hash));
        true
    } else {
        false
    }
}

pub(super) fn save_vulkan_cache(cache: &wgpu::PipelineCache, key: &[u8; 32]) {
    if !enabled() {
        return;
    }
    let Some(dir) = cache_dir() else { return };
    if let Some(data) = cache.get_data() {
        if !data.is_empty() {
            save_if_changed(&dir, key, &data, &mut ON_DISK.lock());
        }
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
        let payload = b"hello vulkan pipeline cache".to_vec();
        save_record(&dir, &key, &payload);
        assert_eq!(load_record(&dir, &key), Some(payload.clone()));

        let mut wrong = key;
        wrong[0] ^= 1;
        assert_eq!(load_record(&dir, &wrong), None);

        let path = dir.join(record_name(&key));
        let mut bytes = fs::read(&path).unwrap();
        bytes[HEADER_LEN] ^= 0x80;
        fs::write(&path, &bytes).unwrap();
        assert_eq!(load_record(&dir, &key), None);

        fs::write(&path, &bytes[..HEADER_LEN - 1]).unwrap();
        assert_eq!(load_record(&dir, &key), None);

        let mut bad_hdr = [0u8; HEADER_LEN];
        bad_hdr[..8].copy_from_slice(MAGIC);
        bad_hdr[8..40].copy_from_slice(&key);
        bad_hdr[40..48].copy_from_slice(&((MAX_CACHE_BYTES + 1) as u64).to_le_bytes());
        let mut sha = Sha256::new();
        sha.update(&bad_hdr);
        let mut hostile = bad_hdr.to_vec();
        hostile.extend_from_slice(&sha.finalize());
        fs::write(&path, &hostile).unwrap();
        assert_eq!(load_record(&dir, &key), None);

        // Stale Vulkan and old DX12 `.bin` files are pruned; fresh `.tmp` files
        // are left alone so a concurrent writer is not disturbed.
        fs::write(dir.join("vk-old.bin"), b"stale").unwrap();
        fs::write(dir.join("dx12-old.bin"), b"stale").unwrap();
        fs::write(dir.join("vk-inflight.tmp"), b"busy").unwrap();
        save_record(&dir, &key, &payload);
        let mut kept: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        kept.sort();
        assert_eq!(kept, vec![record_name(&key), "vk-inflight.tmp".into()]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn allow_flag_disables_cache() {
        let prev = ALLOW_CACHE.swap(false, Ordering::Relaxed);
        assert!(!enabled());
        ALLOW_CACHE.store(prev, Ordering::Relaxed);
    }

    #[test]
    fn save_if_changed_skips_identical_payload() {
        let dir = temp_dir("unchanged");
        let key = [0x11u8; 32];
        let payload = b"warm vulkan cache payload";
        let mut last = None;
        assert!(save_if_changed(&dir, &key, payload, &mut last));
        assert!(!save_if_changed(&dir, &key, payload, &mut last));
        assert!(save_if_changed(
            &dir,
            &key,
            b"updated vulkan cache payload",
            &mut last
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
