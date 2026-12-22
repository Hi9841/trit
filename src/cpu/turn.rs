//! The CPU calls of a process, in the order they came: one on all of the CPU,
//! or two next to each other, each on its own L3 domain.
//!
//! The steps of two calls that ran together took turns on one team, and the
//! two teams of a process shared its cores: every call waited at every step.
//! At half load, the slowest 1 % of Parakeet Redux calls took 260 to 470 ms,
//! and with Whisper in the same process 730 to 1000 ms. Alone, they take 70.
//!
//! On a CPU with two L3 domains, calls that meet run two at a time: a call
//! waited for the whole of the one before it. A domain has its own team and
//! its own cache, so the steps of the two do not wait for each other. A call
//! that runs alone keeps the team of its spread, and is as fast as before.
//!
//! A long call gives its turn away at its next `pass` after `SLICE`: between
//! the windows of a recording, the tokens of a language model, and the blocks
//! of a voice. A voice also gives it away while its caller has a part.
//!
//! A call must hold no lock at a `pass` that another call can want: that call
//! would wait for the lock with the turn, and this one for the turn.

use super::Spread;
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

/// Where a call runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    /// Alone, on the team of its spread.
    Whole,
    /// On the first L3 domain, with the team of `Spread::OneCache`.
    First,
    /// On another L3 domain, with a team of its own.
    Second,
}

struct Call {
    number: u64,
    thread: Thread,
    spread: Spread,
    /// `None` while the call waits.
    lane: Option<Lane>,
}

/// The calls that run or wait, the running ones first.
struct Calls {
    list: VecDeque<Call>,
    /// When a call last came while another one ran or waited.
    met: Option<Instant>,
}

static CALLS: Mutex<Calls> = Mutex::new(Calls {
    list: VecDeque::new(),
    met: None,
});

/// How long calls start on one domain after two of them met. The next call
/// then starts at once, and not after a call that has every core. At half
/// load, calls of Parakeet Redux took 13 % less CPU time with this.
const MEET_FOR: Duration = Duration::from_millis(500);

#[derive(Clone, Copy)]
struct Mine {
    number: u64,
    since: Instant,
    spread: Spread,
    lane: Lane,
}

thread_local! {
    /// This thread's call in `CALLS`, and when its turn began.
    static MINE: Cell<Option<Mine>> = const { Cell::new(None) };
}

/// The team that runs the steps of `spread` on this thread.
pub(super) fn slot(spread: Spread) -> usize {
    match MINE.get().map(|mine| mine.lane) {
        None | Some(Lane::Whole) => spread.slot(),
        Some(Lane::First) => Spread::OneCache.slot(),
        Some(Lane::Second) => super::SECOND_SLOT,
    }
}

/// Whether another call runs next to the one of this thread.
pub(super) fn beside() -> bool {
    CALLS.lock().running().count() > 1
}

/// The lane of the next call, of `spread`: `running` holds the lanes in use,
/// `meet` says that calls meet now, and `two` that the CPU has two domains.
fn free_lane(running: &[Lane], spread: Spread, meet: bool, two: bool) -> Option<Lane> {
    match running {
        // A model of one domain leaves the other one free for the next call.
        [] if two && (meet || spread == Spread::OneCache) => Some(Lane::First),
        [] => Some(Lane::Whole),
        [Lane::First] => Some(Lane::Second),
        [Lane::Second] => Some(Lane::First),
        _ => None,
    }
}

impl Calls {
    fn running(&self) -> impl Iterator<Item = Lane> + '_ {
        self.list.iter().filter_map(|call| call.lane)
    }

    fn wait(&self) -> bool {
        self.list.iter().any(|call| call.lane.is_none())
    }

    /// Starts the calls that have a place now.
    fn start(&mut self, two: bool) {
        if self.list.len() > 1 {
            self.met = Some(Instant::now());
        }
        let meet = self.met.is_some_and(|at| at.elapsed() < MEET_FOR);
        while self.wait() {
            let running: Vec<Lane> = self.running().collect();
            let next = self.list.iter_mut().find(|call| call.lane.is_none());
            let Some(next) = next else { return };
            let Some(lane) = free_lane(&running, next.spread, meet, two) else {
                return;
            };
            next.lane = Some(lane);
            next.thread.unpark();
        }
    }
}

/// The turn of the calling thread, until it drops.
pub struct Turn(PhantomData<*const ()>);

/// Waits for the calls that came before, for a call on the team of `spread`.
/// `None` when `cancelled` says so first.
pub fn take(spread: Spread, cancelled: impl Fn() -> bool) -> Option<Turn> {
    wait(spread, &cancelled).then_some(Turn(PhantomData))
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
    let Some(mine) = MINE.get().filter(|mine| mine.since.elapsed() >= slice) else {
        return;
    };
    let must_move = {
        let calls = CALLS.lock();
        // The calls next to this one have ended: take the whole CPU again.
        let best = free_lane(&[], mine.spread, false, super::two_domains());
        calls.wait() || (calls.list.len() == 1 && best != Some(mine.lane))
    };
    if must_move {
        super::team::rest();
        leave();
        if wait(mine.spread, cancelled) {
            super::follow(mine.spread);
        }
    }
}

/// Runs `run`, which can wait for anything, without the turn.
pub fn without<T>(run: impl FnOnce() -> T) -> T {
    /// Takes the turn back also when `run` panics: `Turn` still drops after.
    struct Back(Spread);
    impl Drop for Back {
        fn drop(&mut self) {
            wait(self.0, &|| false);
            super::follow(self.0);
        }
    }
    let Some(mine) = MINE.get() else {
        return run();
    };
    super::team::rest();
    leave();
    let _back = Back(mine.spread);
    run()
}

fn wait(spread: Spread, cancelled: &dyn Fn() -> bool) -> bool {
    let two = super::two_domains();
    let number = {
        let mut calls = CALLS.lock();
        let number = calls.list.back().map_or(1, |last| last.number + 1);
        calls.list.push_back(Call {
            number,
            thread: std::thread::current(),
            spread,
            lane: None,
        });
        calls.start(two);
        number
    };
    loop {
        let lane = CALLS
            .lock()
            .list
            .iter()
            .find(|call| call.number == number)
            .and_then(|call| call.lane);
        if let Some(lane) = lane {
            MINE.set(Some(Mine {
                number,
                since: Instant::now(),
                spread,
                lane,
            }));
            return true;
        }
        if cancelled() {
            remove(number);
            return false;
        }
        std::thread::park_timeout(LOOK_FOR_CANCEL);
    }
}

fn leave() {
    if let Some(mine) = MINE.take() {
        remove(mine.number);
    }
}

fn remove(number: u64) {
    let mut calls = CALLS.lock();
    calls.list.retain(|call| call.number != number);
    calls.start(super::two_domains());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Starts `run` on a thread and returns when that thread waits.
    fn waiting<'s, T: Send + 's>(
        scope: &'s std::thread::Scope<'s, '_>,
        run: impl FnOnce() -> T + Send + 's,
    ) -> std::thread::ScopedJoinHandle<'s, T> {
        let before = CALLS.lock().list.len();
        let handle = scope.spawn(run);
        while CALLS.lock().list.len() == before {
            std::thread::yield_now();
        }
        handle
    }

    #[test]
    fn two_calls_run_at_once_on_two_domains() {
        use Lane::{First, Second, Whole};
        use Spread::{AllCores, OneCache};
        let none = || Calls {
            list: VecDeque::new(),
            met: None,
        };
        let came = |calls: &mut Calls, spread, two| {
            calls.list.push_back(Call {
                number: 0,
                thread: std::thread::current(),
                spread,
                lane: None,
            });
            calls.start(two);
        };
        let ended = |calls: &mut Calls| {
            calls.list.pop_front();
            calls.start(true);
        };
        let lanes = |calls: &Calls| calls.list.iter().map(|c| c.lane).collect::<Vec<_>>();

        // A call of all cores runs alone. The calls that wait for it run two at a time.
        let mut calls = none();
        for _ in 0..4 {
            came(&mut calls, AllCores, true);
        }
        assert_eq!(lanes(&calls), [Some(Whole), None, None, None]);
        ended(&mut calls);
        assert_eq!(lanes(&calls), [Some(First), Some(Second), None]);
        ended(&mut calls);
        assert_eq!(lanes(&calls), [Some(Second), Some(First)]);
        ended(&mut calls);
        ended(&mut calls);
        // Calls met: the next one leaves a domain free. Later, it takes all cores.
        came(&mut calls, AllCores, true);
        assert_eq!(lanes(&calls), [Some(First)]);
        ended(&mut calls);
        calls.met = Instant::now().checked_sub(MEET_FOR);
        came(&mut calls, AllCores, true);
        assert_eq!(lanes(&calls), [Some(Whole)]);

        // A model of one domain always leaves the other one free.
        let mut calls = none();
        came(&mut calls, OneCache, true);
        came(&mut calls, AllCores, true);
        assert_eq!(lanes(&calls), [Some(First), Some(Second)]);

        // With one domain, one call at a time.
        let mut calls = none();
        came(&mut calls, OneCache, false);
        came(&mut calls, OneCache, false);
        assert_eq!(lanes(&calls), [Some(Whole), None]);
    }

    // One test: the turn is one for the process, and tests run together.
    #[test]
    fn calls_run_in_the_order_they_came() {
        let order = Mutex::new(Vec::new());
        let note = |name: &'static str| order.lock().push(name);
        std::thread::scope(|scope| {
            let long = take(Spread::AllCores, || false).expect("no call is cancelled");
            waiting(scope, || {
                let _turn = take(Spread::AllCores, || false);
                note("first");
            });
            // Not `waiting`: this call can come and go before a look at `CALLS`.
            let cancelled = scope.spawn(|| take(Spread::AllCores, || true).is_none());
            assert!(cancelled.join().expect("a cancelled call ends"));
            waiting(scope, || {
                let _turn = take(Spread::AllCores, || false);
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
                        let _turn = take(Spread::AllCores, || false);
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
                let _turn = take(Spread::AllCores, || false);
                without(|| panic!("the caller's function"));
            });
            assert!(panic.join().is_err());
            drop(take(Spread::AllCores, || false));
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
        assert!(CALLS.lock().list.is_empty());
    }
}
