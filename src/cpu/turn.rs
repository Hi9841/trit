//! One call at a time on the CPU, in the order the calls came.
//!
//! The steps of two calls that ran together took turns on one team, and the
//! two teams of a process shared its cores: every call waited at every step.
//! At half load, the slowest 1 % of Parakeet Redux calls took 260 to 470 ms,
//! and with Whisper in the same process 730 to 1000 ms. Alone, they take 70.
//!
//! A long call gives its turn away at its next `pass` after `SLICE`: between
//! the windows of a recording, the tokens of a language model, and the blocks
//! of a voice. A voice also gives it away while its caller has a part.
//!
//! A call must hold no lock at a `pass` that another call can want: that call
//! would wait for the lock with the turn, and this one for the turn.

use parking_lot::Mutex;
use std::cell::Cell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::thread::Thread;
use std::time::{Duration, Instant};

/// How soon a call that waits sees that it was cancelled.
const LOOK_FOR_CANCEL: Duration = Duration::from_millis(20);

/// How long a call keeps its turn while others wait. Most dictations end in
/// this time, and a change of calls costs well under 1 % of it.
const SLICE: Duration = Duration::from_millis(20);

/// The slice of a language model. Its calls are shorter than the sentences of
/// a voice, and with one slice for both they waited as long: next to a voice,
/// the p95 of the cleaner was 1.5 times that of calls that ran together.
const TEXT_SLICE: Duration = Duration::from_millis(50);

/// The calls that run or wait, the running one first.
static CALLS: Mutex<VecDeque<(u64, Thread)>> = Mutex::new(VecDeque::new());

thread_local! {
    /// This thread's number in `CALLS`, and when its turn began.
    static MINE: Cell<Option<(u64, Instant)>> = const { Cell::new(None) };
}

/// The turn of the calling thread, until it drops.
pub struct Turn(PhantomData<*const ()>);

/// Waits for the calls that came before. `None` when `cancelled` says so first.
pub fn take(cancelled: impl Fn() -> bool) -> Option<Turn> {
    wait(&cancelled).then_some(Turn(PhantomData))
}

impl Drop for Turn {
    fn drop(&mut self) {
        leave();
    }
}

/// Lets the calls that wait go first when this one has had its `SLICE`. A
/// thread with no turn does nothing. Call it between jobs of the team.
/// After a cancel the thread has no turn, and its call must end.
pub fn pass(cancelled: impl Fn() -> bool) {
    pass_after(SLICE, &cancelled);
}

/// `pass` between the tokens of a language model.
pub fn pass_text() {
    pass_after(TEXT_SLICE, &|| false);
}

fn pass_after(slice: Duration, cancelled: &dyn Fn() -> bool) {
    let due = MINE
        .get()
        .is_some_and(|(_, since)| since.elapsed() >= slice);
    if due && CALLS.lock().len() > 1 {
        super::team::rest();
        leave();
        wait(cancelled);
    }
}

/// Runs `run`, which can wait for anything, without the turn.
pub fn without<T>(run: impl FnOnce() -> T) -> T {
    /// Takes the turn back also when `run` panics: `Turn` still drops after.
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            wait(&|| false);
        }
    }
    if MINE.get().is_none() {
        return run();
    }
    super::team::rest();
    leave();
    let _back = Back;
    run()
}

fn wait(cancelled: &dyn Fn() -> bool) -> bool {
    let mine = {
        let mut calls = CALLS.lock();
        let mine = calls.back().map_or(1, |(last, _)| last + 1);
        calls.push_back((mine, std::thread::current()));
        mine
    };
    MINE.set(Some((mine, Instant::now())));
    while CALLS.lock().front().is_none_or(|(first, _)| *first != mine) {
        if cancelled() {
            leave();
            return false;
        }
        std::thread::park_timeout(LOOK_FOR_CANCEL);
    }
    MINE.set(Some((mine, Instant::now())));
    true
}

fn leave() {
    let Some((mine, _)) = MINE.take() else {
        return;
    };
    let mut calls = CALLS.lock();
    calls.retain(|(call, _)| *call != mine);
    let next = calls.front().map(|(_, thread)| thread.clone());
    drop(calls);
    if let Some(next) = next {
        next.unpark();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Starts `run` on a thread and returns when that thread waits.
    fn waiting<'s, T: Send + 's>(
        scope: &'s std::thread::Scope<'s, '_>,
        run: impl FnOnce() -> T + Send + 's,
    ) -> std::thread::ScopedJoinHandle<'s, T> {
        let before = CALLS.lock().len();
        let handle = scope.spawn(run);
        while CALLS.lock().len() == before {
            std::thread::yield_now();
        }
        handle
    }

    // One test: the turn is one for the process, and tests run together.
    #[test]
    fn calls_run_in_the_order_they_came() {
        let order = Mutex::new(Vec::new());
        let note = |name: &'static str| order.lock().push(name);
        std::thread::scope(|scope| {
            let long = take(|| false).expect("no call is cancelled");
            waiting(scope, || {
                let _turn = take(|| false);
                note("first");
            });
            // Not `waiting`: this call can come and go before a look at `CALLS`.
            let cancelled = scope.spawn(|| take(|| true).is_none());
            assert!(cancelled.join().expect("a cancelled call ends"));
            waiting(scope, || {
                let _turn = take(|| false);
                note("second");
            });
            note("window 1");
            // The slice is not over: the turn stays.
            pass_after(Duration::MAX, &|| false);
            note("window 1, still");
            pass_after(Duration::ZERO, &|| false);
            note("window 2");
            // Another call runs to its end while this one is in its caller.
            without(|| {
                scope
                    .spawn(|| {
                        let _turn = take(|| false);
                        note("inside");
                    })
                    .join()
                    .expect("the call inside ends");
            });
            // Without a call that waits, the turn stays.
            pass_after(Duration::ZERO, &|| false);
            drop(long);
            // A panic gives the turn away.
            let panic = scope.spawn(|| {
                let _turn = take(|| false);
                without(|| panic!("the caller's function"));
            });
            assert!(panic.join().is_err());
            drop(take(|| false));
        });
        let expected = [
            "window 1",
            "window 1, still",
            "first",
            "second",
            "window 2",
            "inside",
        ];
        assert_eq!(*order.lock(), expected);
        assert!(CALLS.lock().is_empty());
    }
}
