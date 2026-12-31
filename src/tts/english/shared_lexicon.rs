//! The lexicons that `trit::phonemize` keeps between its calls, one per
//! accent. A voice keeps its own.

use super::lexicon::Lexicon;
use parking_lot::Mutex;
use std::sync::Arc;

static AMERICAN: SharedLexicon = SharedLexicon::new(false);
static BRITISH: SharedLexicon = SharedLexicon::new(true);

/// Frees both lexicons. A call that still reads one keeps it until it ends.
pub fn release_shared_lexicons() {
    AMERICAN.release();
    BRITISH.release();
}

pub struct SharedLexicon {
    pub british: bool,
    slot: Mutex<Option<Arc<Lexicon>>>,
}

impl SharedLexicon {
    const fn new(british: bool) -> Self {
        Self {
            british,
            slot: Mutex::new(None),
        }
    }

    pub fn of(british: bool) -> &'static Self {
        if british {
            &BRITISH
        } else {
            &AMERICAN
        }
    }

    /// The lexicon of an earlier call. The lock is free again when this
    /// returns: a model load may call `release_memory`, which takes it.
    pub fn cached(&self) -> Option<Arc<Lexicon>> {
        self.slot.lock().clone()
    }

    /// Calls at the same time wait for one `load`. An error is not kept.
    pub fn get_or_load(
        &self,
        load: impl FnOnce() -> Result<Lexicon, String>,
    ) -> Result<Arc<Lexicon>, String> {
        let mut slot = self.slot.lock();
        if let Some(lexicon) = &*slot {
            return Ok(Arc::clone(lexicon));
        }
        let lexicon = Arc::new(load()?);
        *slot = Some(Arc::clone(&lexicon));
        Ok(lexicon)
    }

    fn release(&self) {
        // Dropped after the lock is free: that takes milliseconds.
        let _lexicon = self.slot.lock().take();
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    /// A slot with an empty lexicon in it, and that lexicon.
    pub fn filled() -> (SharedLexicon, Arc<Lexicon>) {
        let shared = SharedLexicon::new(false);
        let lexicon = shared.get_or_load(|| Ok(Lexicon::default())).unwrap();
        (shared, lexicon)
    }

    #[test]
    fn a_later_call_gets_the_same_lexicon() {
        let (shared, first) = filled();
        let later = shared.get_or_load(|| panic!("loaded twice")).unwrap();
        assert!(Arc::ptr_eq(&first, &later));
    }

    #[test]
    fn calls_at_the_same_time_load_once() {
        let shared = SharedLexicon::new(false);
        let start = std::sync::Barrier::new(4);
        let loads = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    start.wait();
                    shared.get_or_load(|| {
                        loads.fetch_add(1, Relaxed);
                        Ok(Lexicon::default())
                    })
                });
            }
        });
        assert_eq!(loads.into_inner(), 1);
    }

    #[test]
    fn a_failed_load_is_not_kept() {
        let shared = SharedLexicon::new(false);
        let failed = shared.get_or_load(|| Err("no tagger".into()));
        assert_eq!(failed.err(), Some("no tagger".into()));
        assert!(shared.cached().is_none());
    }

    #[test]
    fn a_lexicon_stays_when_no_call_uses_it() {
        let (shared, lexicon) = filled();
        drop(lexicon);
        assert!(shared.cached().is_some());
    }

    #[test]
    fn release_frees_a_lexicon_that_no_call_uses() {
        let (shared, lexicon) = filled();
        let freed = Arc::downgrade(&lexicon);
        drop(lexicon);
        shared.release();
        assert!(freed.upgrade().is_none());
    }

    #[test]
    fn release_leaves_a_running_call_its_lexicon() {
        let (shared, running) = filled();
        shared.release();
        assert!(shared.cached().is_none());
        assert_eq!(Arc::strong_count(&running), 1);
    }
}
