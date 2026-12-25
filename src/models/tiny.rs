//! Small model folders with random weights, for tests that compare the text of
//! two engines. A test with a real model needs a download, so it runs nowhere.

use std::path::{Path, PathBuf};

pub(crate) struct Tiny {
    entries: Vec<(String, Vec<usize>, Vec<f32>)>,
    seed: u64,
}

impl Tiny {
    pub(crate) fn new() -> Self {
        Self {
            entries: Vec::new(),
            seed: 0x1234_5678_9abc_def0,
        }
    }

    /// The next random value in `-1..1`.
    pub(crate) fn next(&mut self) -> f32 {
        self.seed = self
            .seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.seed >> 40) as f32 / 8_388_608.0 - 1.0
    }

    /// A tensor of values in `-most..most`.
    pub(crate) fn random(&mut self, name: impl Into<String>, shape: &[usize], most: f32) {
        let values = (0..shape.iter().product())
            .map(|_| most * self.next())
            .collect();
        self.entries.push((name.into(), shape.to_vec(), values));
    }

    /// A vector of one value.
    pub(crate) fn same(&mut self, name: impl Into<String>, len: usize, value: f32) {
        self.entries
            .push((name.into(), vec![len], vec![value; len]));
    }

    /// The values of the tensor added last.
    pub(crate) fn last(&mut self) -> &mut [f32] {
        &mut self.entries.last_mut().expect("a tensor").2
    }

    /// Writes `model.safetensors` to an empty folder of this process.
    pub(crate) fn write(self, folder: &str) -> Folder {
        let dir = std::env::temp_dir().join(format!("trit_{folder}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_tensors(&dir, self.entries);
        Folder(dir)
    }
}

/// Counts the tokens that a GPU engine has to give. Random weights have near
/// ties, where another order of the additions gives another token, and all the
/// tokens after it. So of each text only the tokens count that the CPU also
/// gives with the weights in another precision.
#[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
#[derive(Default, Debug)]
pub(crate) struct Agreement {
    pub right: usize,
    pub sure: usize,
}

#[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
impl Agreement {
    pub(crate) fn add<T: PartialEq>(&mut self, got: &[T], cpu: &[T], other: &[T]) {
        let same = |a: &[T], b: &[T]| a.iter().zip(b).take_while(|(a, b)| a == b).count();
        let sure = same(cpu, other);
        self.sure += sure;
        self.right += same(got, cpu).min(sure);
    }

    /// Fails when less than nine of ten of at least `least` tokens are right.
    pub(crate) fn check(&self, least: usize, what: &str) {
        assert!(self.sure >= least, "{what}: too few tokens, {self:?}");
        assert!(10 * self.right >= 9 * self.sure, "{what}: {self:?}");
    }
}

/// Writes tensors of a name, a shape, and f32 values as `model.safetensors`.
pub(crate) fn write_tensors(dir: &Path, tensors: Vec<(String, Vec<usize>, Vec<f32>)>) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let offsets = [start, data.len()];
        let entry = serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": offsets});
        header.insert(name, entry);
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
}

/// A folder that is gone when it drops.
pub(crate) struct Folder(PathBuf);

impl std::ops::Deref for Folder {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
