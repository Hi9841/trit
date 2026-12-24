//! The CPU weights of a model whose engine is on the GPU. Most calls never
//! need them, so the first one that does reads them: after a GPU error, or for
//! a step that only the CPU runs.

use super::files::Files;
use crate::Precision;
use std::path::PathBuf;
use std::sync::OnceLock;

pub(crate) struct OnCpu<T> {
    model: OnceLock<T>,
    /// Where `get` reads the weights, `None` when they are there already.
    source: Option<(PathBuf, Precision)>,
}

impl<T> OnCpu<T> {
    /// Weights that the load of the model read.
    pub(crate) fn ready(model: T) -> Self {
        Self {
            model: OnceLock::from(model),
            source: None,
        }
    }

    /// Weights that `get` reads from `files` when a call needs them.
    #[cfg(feature = "gpu")]
    pub(crate) fn later(files: &Files, precision: Precision) -> Self {
        // A program can change its folder between the load and the call.
        let dir = files.dir();
        let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        Self {
            model: OnceLock::new(),
            source: Some((dir, precision)),
        }
    }

    /// The weights, when a call needed them before.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn loaded(&self) -> Option<&T> {
        self.model.get()
    }

    /// The weights, with `load` for the first call that needs them.
    ///
    /// # Panics
    /// When they cannot be read: the folder is gone, or the memory is full.
    /// Zeros in their place gave a text that the model never made, and an empty
    /// text looks like silence. The C ABI gives the panic as an error, and the
    /// next call tries again.
    pub(crate) fn get(&self, load: impl FnOnce(&Files, Precision) -> Result<T, String>) -> &T {
        self.model.get_or_init(|| {
            let (dir, precision) = self.source.as_ref().expect("weights that are ready");
            let loaded = crate::cpu::store::in_turn(|| load(&Files::open(dir)?, *precision));
            loaded.unwrap_or_else(|error| {
                panic!("the GPU did not run this call, and the CPU cannot: {error}")
            })
        })
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    #[test]
    fn a_load_that_fails_is_an_error_and_the_next_call_tries_again() {
        let dir = std::env::temp_dir().join(format!("trit_on_cpu_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let weights = OnCpu::later(&Files::open(&dir).unwrap(), Precision::Auto);
        let get = |loaded: Result<i32, String>| {
            let get = std::panic::AssertUnwindSafe(|| *weights.get(|_, _| loaded));
            std::panic::catch_unwind(get).ok()
        };
        assert_eq!(get(Err("no memory".into())), None);
        assert_eq!(weights.loaded(), None);
        assert_eq!(get(Ok(7)), Some(7));
        assert_eq!(get(Err("not read again".into())), Some(7));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
