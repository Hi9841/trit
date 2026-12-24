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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
    /// The second thread of a long call (`parts`), not a call of its own.
    helper: bool,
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
    helper: bool,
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
/// `share` leaves a domain free for another one, and `two` says that the CPU
/// has two domains.
fn free_lane(running: &[Lane], spread: Spread, share: bool, two: bool) -> Option<Lane> {
    match running {
        // A model of one domain leaves the other one free for the next call.
        [] if two && (share || spread == Spread::OneCache) => Some(Lane::First),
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

    /// Whether calls meet now.
    fn meet(&self) -> bool {
        self.met.is_some_and(|at| at.elapsed() < MEET_FOR)
    }

    fn wait(&self) -> bool {
        self.list.iter().any(|call| call.lane.is_none())
    }

    /// Starts the calls that have a place now.
    fn start(&mut self, two: bool) {
        if self.list.iter().filter(|call| !call.helper).count() > 1 {
            self.met = Some(Instant::now());
        }
        // A helper needs the other domain, so its call must not take both.
        let share = self.meet() || self.list.iter().any(|call| call.helper);
        while self.wait() {
            let running: Vec<Lane> = self.running().collect();
            let next = self.list.iter_mut().find(|call| call.lane.is_none());
            let Some(next) = next else { return };
            let Some(lane) = free_lane(&running, next.spread, share, two) else {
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
    wait(spread, false, &cancelled).then_some(Turn(PhantomData))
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
        if wait(mine.spread, mine.helper, cancelled) {
            super::follow(mine.spread);
        }
    }
}

/// Runs `run`, which can wait for anything, without the turn.
pub fn without<T>(run: impl FnOnce() -> T) -> T {
    /// Takes the turn back also when `run` panics: `Turn` still drops after.
    struct Back(Mine);
    impl Drop for Back {
        fn drop(&mut self) {
            wait(self.0.spread, self.0.helper, &|| false);
            super::follow(self.0.spread);
        }
    }
    let Some(mine) = MINE.get() else {
        return run();
    };
    super::team::rest();
    leave();
    let _back = Back(mine);
    run()
}

/// Runs the parts of a long call, the windows of a recording, and gives what
/// `run` made of each, in their order. A part that `cancelled` stopped is not
/// in the list.
///
/// With `together` and two L3 domains, a second thread takes parts too, so two
/// run at a time. It works only while no other call needs the CPU. The turn of
/// the caller ends with the last part that it runs.
pub fn parts<T: Send>(
    count: usize,
    together: bool,
    cancelled: impl Fn() -> bool + Sync,
    run: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    /// Leaves no part to the helper when the caller ends, also by a panic: the
    /// scope waits for the helper, which would wait for the caller's turn.
    struct NoneLeft<'a>(&'a AtomicUsize, usize);
    impl Drop for NoneLeft<'_> {
        fn drop(&mut self) {
            self.0.store(self.1, Ordering::Relaxed);
        }
    }
    let next = AtomicUsize::new(0);
    let done = || cancelled() || next.load(Ordering::Relaxed) >= count;
    // Runs parts until none is left, or `stop`.
    let work = |stop: &dyn Fn() -> bool| {
        let mut made = Vec::new();
        while !done() && !stop() {
            let part = next.fetch_add(1, Ordering::Relaxed);
            if part < count {
                made.push((part, run(part)));
            }
            if !done() {
                // Until `done`: when the other thread takes the last part, this
                // one has nothing to do. It waited for the turns of other calls,
                // and the end of the recording waited for it.
                pass(done);
            }
        }
        made
    };
    let mut made = match MINE.get() {
        Some(mine) if together && count >= fewest_parts(mine.spread) && super::two_domains() => {
            std::thread::scope(|scope| {
                let helper = scope.spawn(|| {
                    let mut made = Vec::new();
                    while !done() {
                        if CALLS.lock().meet() {
                            std::thread::sleep(LOOK_FOR_CANCEL);
                        } else if wait(mine.spread, true, &done) {
                            let _turn = Turn(PhantomData);
                            let _team = super::enter(mine.spread);
                            made.extend(work(&|| CALLS.lock().meet()));
                        }
                    }
                    made
                });
                let none_left = NoneLeft(&next, count);
                split();
                let mut made = work(&|| false);
                drop(none_left);
                super::team::rest();
                leave();
                match helper.join() {
                    Ok(others) => made.extend(others),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
                made
            })
        }
        _ => work(&|| false),
    };
    made.sort_by_key(|(part, _)| *part);
    made.into_iter().map(|(_, value)| value).collect()
}

/// The fewest parts that take less time two at a time. A model that uses every
/// core has half of them for the last part of an odd count: with 2 or 3
/// windows Parakeet Redux took 3 % more time, with 7 windows 10 % less.
fn fewest_parts(spread: Spread) -> usize {
    match spread {
        Spread::OneCache => 2,
        Spread::AllCores => 4,
    }
}

/// Leaves one domain to the helper that comes, unless other calls are there.
fn split() {
    let Some(mine) = MINE.get().filter(|mine| mine.lane == Lane::Whole) else {
        return;
    };
    let mut calls = CALLS.lock();
    if calls.meet() {
        return;
    }
    if let Some(call) = calls.list.iter_mut().find(|c| c.number == mine.number) {
        call.lane = Some(Lane::First);
    }
    calls.start(true);
    drop(calls);
    MINE.set(Some(Mine {
        lane: Lane::First,
        ..mine
    }));
    super::team::rest();
    super::follow(mine.spread);
}

fn wait(spread: Spread, helper: bool, cancelled: &dyn Fn() -> bool) -> bool {
    let two = super::two_domains();
    let number = {
        let mut calls = CALLS.lock();
        let number = calls.list.back().map_or(1, |last| last.number + 1);
        calls.list.push_back(Call {
            number,
            thread: std::thread::current(),
            spread,
            lane: None,
            helper,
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
                helper,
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

/// What `two_domains` says in the tests.
pub(super) static TWO_DOMAINS_IN_TESTS: AtomicBool = AtomicBool::new(false);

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
                helper: false,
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

        // A long call that ran alone again leaves a domain to its helper.
        let mut calls = none();
        came(&mut calls, AllCores, true);
        came(&mut calls, AllCores, true);
        calls.list[1].helper = true;
        calls.met = None;
        assert_eq!(lanes(&calls), [Some(Whole), None]);
        ended(&mut calls);
        came(&mut calls, AllCores, true);
        assert_eq!(lanes(&calls), [Some(First), Some(Second)]);

        // With one domain, one call at a time.
        let mut calls = none();
        came(&mut calls, OneCache, false);
        came(&mut calls, OneCache, false);
        assert_eq!(lanes(&calls), [Some(Whole), None]);
    }

    #[test]
    fn parts_keep_their_order_and_stop_at_a_cancel() {
        // No turn: like a call on the GPU, one part after the other.
        assert_eq!(parts(5, true, || false, |part| part * 2), [0, 2, 4, 6, 8]);
        assert!(parts(0, true, || false, |part| part).is_empty());
        let ran = AtomicUsize::new(0);
        let count = |part| {
            ran.fetch_add(1, Ordering::Relaxed);
            part
        };
        let made = parts(5, true, || ran.load(Ordering::Relaxed) == 2, count);
        assert_eq!(made, [0, 1]);
    }

    /// The turn is one for the process, and tests run together.
    static ONE_TEST: Mutex<()> = Mutex::new(());

    /// The helper of a long call gave its turn away, and two other calls have the
    /// domains when the last part ends.
    #[test]
    fn a_long_call_does_not_wait_for_the_turns_of_others_at_its_end() {
        let _one = ONE_TEST.lock();
        TWO_DOMAINS_IN_TESTS.store(true, Ordering::Relaxed);
        let (stage, ran, running) = (
            &AtomicUsize::new(0),
            &AtomicUsize::new(0),
            &AtomicUsize::new(0),
        );
        let until = |ready: &dyn Fn() -> bool| {
            let start = Instant::now();
            while !ready() && start.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let waiting = || {
            CALLS
                .lock()
                .list
                .iter()
                .filter(|c| c.lane.is_none())
                .count()
        };
        let made = std::thread::scope(|scope| {
            let (sent, made) = std::sync::mpsc::channel();
            scope.spawn(move || {
                let _turn = take(Spread::OneCache, || false);
                let _team = super::super::enter(Spread::OneCache);
                let run = |part| {
                    ran.fetch_add(1, Ordering::Relaxed);
                    // The caller has part 0, the helper part 1, and one of them part 2.
                    until(&|| stage.load(Ordering::Relaxed) > part || part == 2);
                    part
                };
                sent.send(parts(3, true, || false, run))
            });
            until(&|| ran.load(Ordering::Relaxed) == 2);
            let other = |last: usize| {
                let before = waiting();
                scope.spawn(move || {
                    let _turn = take(Spread::OneCache, || false);
                    running.fetch_add(1, Ordering::Relaxed);
                    until(&|| stage.load(Ordering::Relaxed) >= last);
                });
                until(&|| waiting() > before);
            };
            other(3);
            other(4);
            std::thread::sleep(2 * SLICE);
            // The caller goes behind the second call, and the helper behind a third.
            stage.store(1, Ordering::Relaxed);
            until(&|| running.load(Ordering::Relaxed) == 1 && waiting() == 2);
            other(4);
            stage.store(2, Ordering::Relaxed);
            until(&|| running.load(Ordering::Relaxed) == 2 && waiting() == 3);
            // The first call ends, and the caller runs the last part.
            stage.store(3, Ordering::Relaxed);
            let made = made.recv_timeout(Duration::from_secs(3));
            stage.store(4, Ordering::Relaxed);
            made
        });
        TWO_DOMAINS_IN_TESTS.store(false, Ordering::Relaxed);
        assert_eq!(made, Ok(vec![0, 1, 2]));
    }

    #[test]
    fn calls_run_in_the_order_they_came() {
        let _one = ONE_TEST.lock();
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
