//! A model that one published file holds, in place of `config.json` and
//! `model.safetensors`: an NVIDIA NeMo archive, a GGUF file, or a Fermion
//! container. Each gives the config, tensor names, and tokenizer of the
//! Hugging Face checkpoint.

use super::{fermion, gguf, nemo};
use crate::cpu::tensors::Tensors;
use crate::{Device, Precision};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub trait Package {
    /// Whether the package gives file `name` of a Hugging Face folder.
    fn provides(&self, name: &str) -> bool;
    /// File `name` of a Hugging Face folder of this model.
    fn file(&self, name: &str) -> Result<String, String>;
    fn tensors(&self, precision: Precision, device: Device) -> Result<Tensors, String>;
}

enum Selection {
    NoPackage,
    Fermion(PathBuf),
    Nemo(PathBuf),
    Gguf(PathBuf),
    Ambiguous,
}

fn select(dir: &Path) -> Selection {
    match (fermion::find(dir), nemo::find(dir), gguf::find(dir)) {
        (Some(path), None, None) => Selection::Fermion(path),
        (None, Some(path), None) => Selection::Nemo(path),
        (None, None, Some(path)) => Selection::Gguf(path),
        (None, None, None) => Selection::NoPackage,
        _ => Selection::Ambiguous,
    }
}

/// The package of a model folder: its `model.fermion`, or its one `.nemo` or
/// `.gguf` file when the folder has no `config.json`.
pub fn find(dir: &Path) -> Result<Option<Box<dyn Package>>, String> {
    fn boxed(package: impl Package + 'static) -> Option<Box<dyn Package>> {
        Some(Box::new(package))
    }
    match select(dir) {
        Selection::Fermion(path) => fermion::Container::open(&path).map(boxed),
        Selection::Nemo(path) => nemo::Archive::open(&path).map(boxed),
        Selection::Gguf(path) => gguf::Gguf::open(&path).map(boxed),
        Selection::NoPackage => Ok(None),
        Selection::Ambiguous => Err(format!(
            "{} holds more than one model file (.fermion, .nemo, .gguf); keep one model per folder",
            dir.display()
        )),
    }
}

pub fn in_folder(dir: &Path) -> bool {
    !matches!(select(dir), Selection::NoPackage | Selection::Ambiguous)
}

/// The one file in `dir` whose extension is `extension`. Two files of that
/// extension give no way to tell which one the caller means.
pub(crate) fn only_file(dir: &Path, extension: &str) -> Option<PathBuf> {
    let mut files = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext == extension));
    let first = files.next()?;
    files.next().is_none().then_some(first)
}

/// The FastConformer encoder block (`subsampling_conv_kernel_size` 3,
/// `subsampling_conv_stride` 2: NeMo's dw_striding stack).
pub(crate) struct EncShape {
    pub hidden: u64,
    pub intermediate: u64,
    pub heads: u64,
    pub layers: u64,
    pub mels: u64,
    pub conv_kernel: u64,
    pub subsample: u64,
    pub sub_channels: u64,
    pub scale_input: bool,
}

pub(crate) fn encoder_block(shape: EncShape) -> Value {
    json!({
        "hidden_size": shape.hidden,
        "intermediate_size": shape.intermediate,
        "num_attention_heads": shape.heads,
        "num_hidden_layers": shape.layers,
        "num_mel_bins": shape.mels,
        "conv_kernel_size": shape.conv_kernel,
        "subsampling_factor": shape.subsample,
        "subsampling_conv_channels": shape.sub_channels,
        "subsampling_conv_kernel_size": 3,
        "subsampling_conv_stride": 2,
        "scale_input": shape.scale_input,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tensors::{SHARD_INDEX, WEIGHTS};
    use std::fs;

    fn check_layout(name: &str, files: &[&str], recognized: bool, expected_error: Option<&str>) {
        let dir = std::env::temp_dir().join(format!("trit-package-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        for name in files {
            fs::write(dir.join(name), []).unwrap();
        }
        let is_model = crate::locate::is_model(&dir);
        let result = find(&dir).map(|package| package.is_some());
        for name in files {
            fs::remove_file(dir.join(name)).unwrap();
        }
        fs::remove_dir(&dir).unwrap();

        assert_eq!(is_model, recognized, "{name}");
        if let Some(fragment) = expected_error {
            let error = result.unwrap_err();
            assert!(error.contains(fragment), "{name}: {error}");
        } else {
            assert_eq!(result, Ok(false), "{name}");
        }
    }

    #[test]
    fn config_keeps_ordinary_folders_ahead_of_nemo_and_gguf() {
        for weights in [WEIGHTS, SHARD_INDEX] {
            check_layout(
                weights,
                &["config.json", weights, "extra.nemo", "extra.gguf"],
                true,
                None,
            );
        }
        check_layout(
            "config-only",
            &["config.json", "extra.nemo", "extra.gguf"],
            false,
            None,
        );
    }

    #[test]
    fn fermion_keeps_its_config_sidecar() {
        check_layout(
            "fermion-sidecar",
            &["config.json", "model.fermion", "extra.nemo", "extra.gguf"],
            true,
            Some("model.fermion:"),
        );
        check_layout(
            "fermion-with-weights",
            &["config.json", "model.fermion", WEIGHTS],
            true,
            Some("model.fermion:"),
        );
    }

    #[test]
    fn mixed_package_formats_are_ambiguous() {
        for (name, first, second) in [
            ("nemo-gguf", "model.nemo", "model.gguf"),
            ("fermion-nemo", "model.fermion", "model.nemo"),
            ("fermion-gguf", "model.fermion", "model.gguf"),
        ] {
            check_layout(
                name,
                &[first, second],
                false,
                Some("holds more than one model file (.fermion, .nemo, .gguf)"),
            );
        }
    }

    #[test]
    fn duplicate_extensions_do_not_supply_a_candidate() {
        check_layout("duplicate-nemo", &["a.nemo", "b.nemo"], false, None);
        check_layout("duplicate-gguf", &["a.gguf", "b.gguf"], false, None);
        check_layout(
            "duplicate-nemo-single-gguf",
            &["a.nemo", "b.nemo", "model.gguf"],
            true,
            Some("model.gguf:"),
        );
        check_layout(
            "duplicate-gguf-single-nemo",
            &["a.gguf", "b.gguf", "model.nemo"],
            true,
            Some("model.nemo has no model_config.yaml"),
        );
    }
}
