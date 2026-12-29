//! Worker threads for the speech engine.
//!
//! A take runs about 1,200 short parallel steps. A thread pool that puts
//! idle threads to sleep pays about 20 µs to wake them for each step after a
//! short serial gap. These workers spin on a counter while steps keep coming,
//! so a step starts in about a microsecond, and they park after
//! `SPIN_FOR` without work, so an idle app uses no CPU.
//!
//! A step ends when its tasks are done, not when every worker has looked at
//! it. With more ready threads than CPUs (a build on every core), a worker
//! can wait a long time for a CPU; the threads that run take its tasks, and
//! it finds nothing to do when it wakes. Waiting for every worker cost 3 to
//! 5 s of a 6 to 9 s take.
//!
//! Priority does not help against a load on the second hardware thread of a
//! team core: the load takes half of the core and the scheduler has nothing
//! to preempt. A full load on the team's L3 domain cost 1.9 times the quiet
//! time, and on a free domain the same take cost 1.3 times. So a team with a
//! choice of domains moves to the quieter one between runs (`steer`).

use super::pace::{Pace, Seen};
use parking_lot::{Condvar, Mutex};
use std::any::Any;
use std::cell::Cell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Longer than the gaps inside a take, short enough to be invisible as idle CPU.
const SPIN_FOR: Duration = Duration::from_millis(3);

/// A shorter window shows the team's own last run, not the load.
const MIN_LOAD_WINDOW: Duration = Duration::from_millis(200);
/// A longer window shows an idle gap, not the load now.
const MAX_LOAD_WINDOW: Duration = Duration::from_secs(30);
/// The team moves when its domain is this much busier than another, as a
/// fraction of all the domain's processors. One hardware thread on each core
/// is 0.5, and a move costs the warm caches, so noise must not start one.
const MOVE_AT_BUSY_GAP: f64 = 0.25;
/// A team that left its first domain goes back when that domain is at most
/// this much busier than the one it is on. Far from `MOVE_AT_BUSY_GAP`, so
/// the two rules cannot take turns.
const RETURN_AT_BUSY_GAP: f64 = 0.05;
struct Job {
    run: *const (dyn Fn(usize) + Sync),
}

/// Most tasks in one job: the claim word holds 16 bits of task numbers.
const MAX_TASKS: usize = u16::MAX as usize;

/// The claim word: the job number, its task count, and its next task. A
/// thread claims a task with one compare-and-swap on this word, so it can
/// only claim a task of the job that is current at that moment.
fn claim_word(job: u32, tasks: usize, next: usize) -> u64 {
    (u64::from(job) << 32) | ((tasks as u64) << 16) | next as u64
}

/// Isolates hot atomics on their own cache line (128 bytes covers both
/// 64-byte x86 lines and 128-byte Apple Silicon lines) to prevent false
/// sharing between task claiming, completion counting, and job dispatch.
#[repr(align(128))]
pub(super) struct CachePadded<T>(pub(super) T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

struct Shared {
    /// Read-mostly dispatch state (changes once per step or call).
    generation: AtomicUsize,
    job: AtomicPtr<Job>,
    /// Bumped by `request_collect`; each worker calls `mi_collect(true)` on
    /// its own thread when idle instead of blocking `submit` on a spin barrier.
    collect_gen: AtomicU64,
    /// The generation when the last call ended (`Entered` stores it). A
    /// worker with no job after it parks at once: the 3 ms of spin after the
    /// last step of a call were 21 ms of CPU for each Parakeet call.
    rest: AtomicUsize,
    /// The threads that take tasks, the caller included: worker `i` takes
    /// tasks while `i + 1 < active`. Android moves an app between sets of
    /// cores as its state changes (the cpuset of a service has fewer cores
    /// than that of the app on screen). Team threads spin, so a team with
    /// more threads than its cores keeps a core from the thread that holds
    /// the step's last task, and each step waits for a time slice. The
    /// others sit out (`fit_to`).
    active: AtomicUsize,
    /// Active threads participating in a live `persistent_run` session (0 when
    /// idle), preventing concurrent `set_active` calls from stranding a barrier.
    persistent_min: AtomicUsize,
    /// See `claim_word`. Own cache line: contended CAS on every task claim.
    claim: CachePadded<AtomicU64>,
    /// Own cache line: contended fetch_add on every task completion.
    done: CachePadded<AtomicUsize>,
    /// Cold / sleep-path fields, separated from `done`.
    parked: CachePadded<AtomicUsize>,
    panicked: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
}

pub(super) struct Config {
    pub threads: usize,
    pub domain: usize,
    pub domains: Vec<usize>,
    /// True when the team spans cores of different speed tiers (e.g. Intel
    /// P+E+LP-E, Apple M5 Pro/Max Super+Performance, Snapdragon big.LITTLE).
    pub heterogeneous: bool,
    /// One logical processor per physical core (fast cores first), so Windows
    /// ideal-processor hints never place two workers on SMT siblings of one core.
    pub core_cpus: Vec<u32>,
    /// Linux/Android multi-word affinity CPU list when pinning CPUs >= 64
    /// (empty when `domain` covers all pinned CPUs or no pinning is needed).
    #[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
    pub pin_cpus: Vec<usize>,
    /// Windows multi-group affinity `(group, mask)` for `Spread::OneCache` on
    /// hosts with more than 64 logical processors.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub pin_group: Option<(u16, usize)>,
}

pub struct Team {
    shared: Arc<Shared>,
    workers: usize,
    /// The worker threads, kept to move them to another domain.
    threads: Vec<JoinHandle<()>>,
    /// Affinity mask of the team's L3 domain, 0 when the team is not pinned.
    domain: AtomicUsize,
    /// The domain the team started on: the one with the largest L3. A small
    /// model lives in that cache: Moonshine tiny takes 17.8 ms there and
    /// 24.4 ms on the 32 MB domain of a 7950X3D.
    home: usize,
    /// Domains of the same size that the team can move to, its own included.
    domains: Vec<usize>,
    /// True when the team mixes fast and slow cores (triggers finer dynamic work stealing).
    heterogeneous: bool,
    /// One logical processor per physical core, fast cores first.
    core_cpus: Vec<u32>,
    /// Multi-word Linux affinity CPU list for >64-CPU L3 pinning.
    #[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
    pin_cpus: Vec<usize>,
    /// Windows multi-group affinity `(group, mask)` for >64-CPU `OneCache` pinning.
    #[cfg_attr(not(windows), allow(dead_code))]
    pin_group: Option<(u16, usize)>,
    /// The last look at the processors.
    load: Mutex<Option<Look>>,
    /// One caller at a time; a nested call from inside a task runs inline.
    submit: Mutex<()>,
}

thread_local! {
    static INSIDE: Cell<bool> = const { Cell::new(false) };
    /// This thread's place in its team: 0 for a caller, then the workers.
    static PLACE: Cell<usize> = const { Cell::new(0) };
    /// The team this thread's steps run on (see `enter`).
    static CURRENT: Cell<usize> = const { Cell::new(0) };
}

impl Team {
    /// `config.threads` includes the calling thread, which works on every job too.
    /// `slot` names the threads: a process can have both teams.
    fn new(slot: usize, config: Config) -> Self {
        let threads = config.threads.max(1);
        let domain = config.domain;
        let shared = Arc::new(Shared {
            generation: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            collect_gen: AtomicU64::new(0),
            // No generation has this value, so no worker rests before a call ends.
            rest: AtomicUsize::new(usize::MAX),
            active: AtomicUsize::new(threads),
            persistent_min: AtomicUsize::new(0),
            claim: CachePadded(AtomicU64::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
            parked: CachePadded(AtomicUsize::new(0)),
            panicked: AtomicBool::new(false),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        });
        let workers = threads.saturating_sub(1);
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let for_worker = Arc::clone(&shared);
            let ideal = ideal_cpu(domain, &config.core_cpus, index + 1, threads);
            let pin_cpus = config.pin_cpus.clone();
            let pin_group = config.pin_group;
            let spawned = std::thread::Builder::new()
                .name(format!("trit-speech-{slot}-{index}"))
                .spawn(move || {
                    if let Some((group, mask)) = pin_group {
                        set_group_affinity(group, mask);
                    } else if !pin_cpus.is_empty() {
                        set_affinity_cpus(&pin_cpus);
                    } else {
                        set_affinity(domain);
                    }
                    set_priority(ABOVE_NORMAL);
                    keep_full_speed();
                    set_ideal(ideal);
                    // A task can ask for the size of its team.
                    CURRENT.set(slot);
                    work(&for_worker, index, domain);
                });
            match spawned {
                Ok(handle) => handles.push(handle),
                // Fewer threads only make the engine slower.
                Err(_) => break,
            }
        }
        // Match `active` to the threads that actually spawned so a fixed-
        // participant persistent barrier never waits on a thread that failed to start.
        shared.active.store(handles.len() + 1, Ordering::Relaxed);
        Self {
            shared,
            workers: handles.len(),
            threads: handles,
            domain: AtomicUsize::new(domain),
            home: domain,
            domains: config.domains,
            heterogeneous: config.heterogeneous,
            core_cpus: config.core_cpus,
            pin_cpus: config.pin_cpus,
            pin_group: config.pin_group,
            load: Mutex::new(None),
            submit: Mutex::new(()),
        }
    }

    /// The domain for the call that starts on this team, team `slot`.
    fn choose_domain(&self, slot: usize) {
        if slot != super::SECOND_SLOT {
            // Two calls at once: the other domain is in use.
            if !super::turn::beside() {
                self.steer();
            }
            return;
        }
        let first = TEAM[super::Spread::OneCache.slot()].get();
        let taken = first.map_or(0, |team| team.domain.load(Ordering::Relaxed));
        if self.domain.load(Ordering::Relaxed) == taken {
            if let Some(free) = self.domains.iter().find(|domain| **domain != taken) {
                self.move_to(*free);
            }
        }
    }

    /// Moves the team to a quieter domain when the load of the last window
    /// shows one. Two runs of a take give the window, so the work before
    /// the end of the take does the looking and the moving.
    fn steer(&self) {
        if self.domains.len() < 2 {
            return;
        }
        let Some(mut load) = self.load.try_lock() else {
            return;
        };
        let Some(processors) = cpu_times() else {
            return;
        };
        let now = Instant::now();
        let window = load.as_ref().map(|look| now.duration_since(look.at));
        if window.is_some_and(|window| window < MIN_LOAD_WINDOW) {
            return;
        }
        let before = load.replace(Look {
            at: now,
            processors,
            own: process_time(),
        });
        let (Some(before), Some(after)) = (before, load.as_ref()) else {
            return;
        };
        if window.is_some_and(|window| window > MAX_LOAD_WINDOW) {
            return;
        }
        let current = self.domain.load(Ordering::Relaxed);
        // The team's own work is on its domain and is no reason to leave it.
        // With it in the count, the domain of a team that works looked half
        // busy next to an idle one, the team moved after each window, and
        // the calls after a move were 25 % slower (cores that slept).
        let own = after.own.saturating_sub(before.own);
        let busy = |domain: usize| {
            let own = if domain == current { own } else { 0 };
            busy_fraction(&before.processors, &after.processors, domain, own)
        };
        {
            use crate::prof::{set, Stage};
            let away = self.domains.iter().filter(|domain| **domain != current);
            let quietest = away.map(|domain| busy(*domain)).fold(1.0, f64::min);
            set(Stage::BusyHere, (busy(current) * 100.0) as u64);
            set(Stage::BusyAway, (quietest * 100.0) as u64);
            set(Stage::Home, u64::from(current == self.home));
        }
        // Back to the first domain when the load that sent the team away
        // is gone: without this a team that moved once stayed away.
        if current != self.home && busy(self.home) - busy(current) <= RETURN_AT_BUSY_GAP {
            self.move_to(self.home);
            return;
        }
        let quietest = self
            .domains
            .iter()
            .copied()
            .min_by(|a, b| busy(*a).total_cmp(&busy(*b)));
        if let Some(domain) = quietest {
            if busy(current) - busy(domain) >= MOVE_AT_BUSY_GAP {
                self.move_to(domain);
            }
        }
    }

    /// Android: lets as many threads take tasks as the team's cores that
    /// `allowed` (the cores the calling thread may use now, 0 when unknown)
    /// holds, and all of the team's cores outside it. With no team core in
    /// `allowed`, the count of `allowed`.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    fn fit_to(&self, allowed: usize) {
        let all = self.workers + 1;
        let usable = if allowed == 0 {
            all
        } else {
            let mask = match self.domain.load(Ordering::Relaxed) & allowed {
                0 => allowed,
                mask => mask,
            };
            (mask.count_ones() as usize).clamp(1, all)
        };
        self.set_active(usable);
    }

    fn set_active(&self, active: usize) {
        let s = &*self.shared;
        let _lock = s.lock.lock();
        let floor = s.persistent_min.load(Ordering::Acquire).max(1);
        let clamped = active.clamp(floor, self.workers + 1);
        let before = s.active.swap(clamped, Ordering::AcqRel);
        if clamped > before {
            s.wake.notify_all();
        }
    }

    #[cfg(any(test, all(feature = "gpu", target_vendor = "apple")))]
    fn use_threads(&self, count: usize) -> UseThreads<'_> {
        let before = self.shared.active.load(Ordering::Relaxed);
        self.set_active(count);
        UseThreads { team: self, before }
    }

    fn move_to(&self, domain: usize) {
        crate::prof::count(crate::prof::Stage::Moves, 1);
        self.domain.store(domain, Ordering::Relaxed);
        let threads = self.workers + 1;
        for (index, handle) in self.threads.iter().enumerate() {
            pin_thread(
                handle,
                domain,
                ideal_cpu(domain, &self.core_cpus, index + 1, threads),
            );
        }
    }

    fn for_each(&self, tasks: usize, run: &(dyn Fn(usize) + Sync)) {
        if tasks <= 1 || self.workers == 0 || INSIDE.get() {
            (0..tasks).for_each(run);
            return;
        }
        if tasks > MAX_TASKS {
            for start in (0..tasks).step_by(MAX_TASKS) {
                let count = MAX_TASKS.min(tasks - start);
                self.for_each(count, &|task| run(start + task));
            }
            return;
        }
        crate::prof::count(crate::prof::Stage::Jobs, 1);
        let _one_caller = self.submit.lock();
        INSIDE.set(true);
        // SAFETY: a thread calls `run` only for a task it claimed while
        // `claim` named this job, and this frame returns only when every
        // claimed task has returned (done == tasks below), so erasing the
        // closure's lifetime cannot outlive the borrow.
        let run: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(run) };
        let job = Job { run };
        let s = &*self.shared;
        // Only the caller, under `submit`, changes the generation.
        let generation = s.generation.load(Ordering::Relaxed).wrapping_add(1);
        s.job
            .store(&job as *const Job as *mut Job, Ordering::Relaxed);
        s.done.store(0, Ordering::Relaxed);
        // Release: a thread that claims a task sees the job and `done` above.
        s.claim
            .store(claim_word(generation as u32, tasks, 0), Ordering::Release);
        s.generation.store(generation, Ordering::SeqCst);
        if s.parked.load(Ordering::SeqCst) > 0 {
            let _lock = s.lock.lock();
            s.wake.notify_all();
        }
        let caller = run_tasks(s);
        while s.done.load(Ordering::Acquire) < tasks {
            std::hint::spin_loop();
        }
        INSIDE.set(false);
        let panicked = s.panicked.swap(false, Ordering::Relaxed);
        if let Some(panic) = caller {
            resume_unwind(panic);
        }
        // A worker's panic goes to the caller, where the C ABI catches it.
        if panicked {
            panic!("a speech worker thread panicked");
        }
    }

    fn persistent_run(&self, pace: Option<&Seen>, run: &(dyn Fn(&Worker<'_>) + Sync)) {
        struct InsideGuard;
        impl Drop for InsideGuard {
            fn drop(&mut self) {
                INSIDE.set(false);
            }
        }
        struct FloorGuard<'a>(&'a Shared);
        impl Drop for FloorGuard<'_> {
            fn drop(&mut self) {
                let _lock = self.0.lock.lock();
                self.0.persistent_min.store(0, Ordering::Release);
            }
        }

        if self.workers == 0 || INSIDE.get() {
            let worker = Worker::single();
            run(&worker);
            return;
        }
        crate::prof::count(crate::prof::Stage::Jobs, 1);
        let one_caller = self.submit.lock();
        let s = &*self.shared;
        // Serialize reading `active` and setting `persistent_min` under `s.lock`
        // so concurrent `fit_to`/`set_active` on Android can never shrink `active`
        // below `participants` and strand the persistent barrier.
        let participants = {
            let _lock = s.lock.lock();
            let p = s.active.load(Ordering::Acquire).clamp(1, self.workers + 1);
            if p > 1 {
                s.persistent_min.store(p, Ordering::Release);
            }
            p
        };
        if participants <= 1 {
            // Release `submit` and mark `INSIDE` before running inline so nested
            // `team::for_each` (e.g. ARM64 i8mm pairing) cannot recursively lock `submit`.
            drop(one_caller);
            INSIDE.set(true);
            let _inside = InsideGuard;
            let worker = Worker::single();
            run(&worker);
            return;
        }
        let _floor = FloorGuard(s);
        let state = PersistentState::new(participants);
        let pace = pace.filter(|pace| pace.step(participants));
        let taken: Vec<AtomicBool> = (0..participants).map(|_| AtomicBool::new(false)).collect();
        let body = |claimed: usize| {
            // A thread takes the rank of its place, so the parts of a decoder
            // step stay on the cores whose caches hold their weights.
            let free = |rank: &usize| !taken[*rank].swap(true, Ordering::Relaxed);
            let place = PLACE.get() % participants;
            let rank = (place..participants)
                .chain(0..place)
                .find(free)
                .unwrap_or(claimed);
            if state.aborted.load(Ordering::Acquire) {
                return;
            }
            let worker = Worker {
                rank,
                count: participants,
                local_sense: Cell::new(false),
                state: Some(&state),
                pace,
                since: Cell::new(None),
            };
            let run = AssertUnwindSafe(|| {
                run(&worker);
                worker.stop_clock();
            });
            if let Err(panic) = catch_unwind(run) {
                state.abort();
                resume_unwind(panic);
            }
        };
        let task_fn: &(dyn Fn(usize) + Sync) = &body;
        INSIDE.set(true);
        let _inside = InsideGuard;
        // SAFETY: `task_fn` borrows `run` and `state`; every claimed task finishes
        // before `done == participants` below, so the borrow never outlives this frame.
        let task_fn: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(task_fn) };
        let job = Job { run: task_fn };
        let generation = s.generation.load(Ordering::Relaxed).wrapping_add(1);
        s.job
            .store(&job as *const Job as *mut Job, Ordering::Relaxed);
        s.done.store(0, Ordering::Relaxed);
        s.claim.store(
            claim_word(generation as u32, participants, 0),
            Ordering::Release,
        );
        s.generation.store(generation, Ordering::SeqCst);
        if s.parked.load(Ordering::SeqCst) > 0 {
            let _lock = s.lock.lock();
            s.wake.notify_all();
        }
        let caller = run_tasks(s);
        while s.done.load(Ordering::Acquire) < participants {
            std::hint::spin_loop();
        }
        drop(_floor);
        drop(_inside);
        let panicked = s.panicked.swap(false, Ordering::Relaxed);
        if let Some(panic) = caller {
            resume_unwind(panic);
        }
        if panicked {
            panic!("a speech worker thread panicked");
        }
    }
}

/// Sense-reversing shared barrier state for one `persistent_run` session.
/// Arrival count, sense bit, and abort flag live on separate 128-byte cache lines.
struct PersistentState {
    participants: usize,
    arrived: CachePadded<AtomicUsize>,
    sense: CachePadded<AtomicUsize>,
    lock: Mutex<()>,
    wake: Condvar,
    aborted: CachePadded<AtomicBool>,
}

impl PersistentState {
    // Bit 0 is the phase. Bit 1 asks the last arrival to wake sleepers.
    const WAITING: usize = 2;

    fn abort(&self) {
        let _guard = self.lock.lock();
        self.aborted.store(true, Ordering::Release);
        self.wake.notify_all();
    }

    #[cold]
    fn park(&self, next: usize) -> bool {
        let mut guard = self.lock.lock();
        // Register only for the old phase. If the last arrival already
        // flipped it, the loop below skips the wait. Otherwise it sees
        // WAITING and takes this lock before notifying, so a wake cannot
        // slip between checking the phase and sleeping.
        let old = next ^ 1;
        let _ = self.sense.compare_exchange(
            old,
            old | Self::WAITING,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        while self.sense.load(Ordering::Acquire) & 1 != next
            && !self.aborted.load(Ordering::Acquire)
        {
            self.wake.wait(&mut guard);
        }
        !self.aborted.load(Ordering::Acquire)
    }

    fn new(participants: usize) -> Self {
        Self {
            participants,
            arrived: CachePadded(AtomicUsize::new(0)),
            sense: CachePadded(AtomicUsize::new(0)),
            lock: Mutex::new(()),
            wake: Condvar::new(),
            aborted: CachePadded(AtomicBool::new(false)),
        }
    }
}

/// One participant inside a [`persistent_run`] session.
pub(crate) struct Worker<'a> {
    rank: usize,
    count: usize,
    local_sense: Cell<bool>,
    state: Option<&'a PersistentState>,
    /// The speeds of the threads, for a step that repeats.
    pace: Option<&'a Seen>,
    /// The split whose part this thread works on, and since when.
    since: Cell<Option<(usize, u64)>>,
}

impl<'a> Worker<'a> {
    fn single() -> Self {
        Self {
            rank: 0,
            count: 1,
            local_sense: Cell::new(false),
            state: None,
            pace: None,
            since: Cell::new(None),
        }
    }

    #[inline(always)]
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    #[inline(always)]
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// The part of `0..total` that this rank does in this phase. In a session
    /// with a [`Pace`](super::pace::Pace) the parts follow the speeds of the
    /// threads, and can change with each step.
    #[inline]
    pub(crate) fn range(&self, total: usize) -> std::ops::Range<usize> {
        self.stop_clock();
        let (part, split) = self.part(total);
        if let Some(split) = split {
            self.since.set(Some((split, ticks())));
        }
        part
    }

    /// The part of this rank, and its split when the session has a pace.
    #[inline]
    fn part(&self, total: usize) -> (std::ops::Range<usize>, Option<usize>) {
        let seen = self
            .pace
            .and_then(|pace| Some((pace, pace.split(total, self.rank)?)));
        match seen {
            Some((pace, split)) => (pace.part(split, self.rank), Some(split)),
            None => {
                let at = |rank: usize| rank * total / self.count;
                (at(self.rank)..at(self.rank + 1), None)
            }
        }
    }

    /// Ends the work on the part of the last `range`.
    #[inline]
    fn stop_clock(&self) {
        if let (Some(pace), Some((split, since))) = (self.pace, self.since.take()) {
            pace.worked(split, self.rank, ticks().wrapping_sub(since));
        }
    }

    /// Ends a step in a session of many. For one rank, while the others wait.
    pub(crate) fn end_step(&self) {
        if let Some(pace) = self.pace {
            pace.step(self.count);
        }
    }

    /// [`range`](Self::range) in blocks of `align`, for a part that several
    /// phases use: its time does not count for the speeds.
    #[inline(always)]
    pub(crate) fn aligned_range(&self, total: usize, align: usize) -> std::ops::Range<usize> {
        let align = align.max(1);
        let (blocks, _) = self.part(total.div_ceil(align));
        (blocks.start * align).min(total)..(blocks.end * align).min(total)
    }

    /// Signals all participants to exit cleanly at or before the next barrier.
    #[inline(always)]
    pub(crate) fn abort(&self) {
        if let Some(st) = self.state {
            st.abort();
        }
    }

    /// Sense-reversing barrier across all session participants. Returns `false`
    /// if any participant panicked or aborted, in which case the caller should
    /// return from the persistent closure without touching shared state further.
    #[inline]
    pub(crate) fn barrier(&self) -> bool {
        let Some(st) = self.state else {
            return true;
        };
        self.stop_clock();
        if st.aborted.load(Ordering::Acquire) {
            return false;
        }
        let next_sense = !self.local_sense.get();
        self.local_sense.set(next_sense);
        let next_sense = usize::from(next_sense);
        let prev = st.arrived.fetch_add(1, Ordering::AcqRel);
        if prev + 1 == st.participants {
            st.arrived.store(0, Ordering::Relaxed);
            if st.sense.swap(next_sense, Ordering::AcqRel) & PersistentState::WAITING != 0 {
                let _guard = st.lock.lock();
                st.wake.notify_all();
            }
            return !st.aborted.load(Ordering::Acquire);
        }
        // Short phases finish while the team spins. Repeated yields after a
        // preemption can keep the entire team competing with the late rank.
        for spins in 0..16_384 {
            if st.sense.load(Ordering::Acquire) & 1 == next_sense {
                return !st.aborted.load(Ordering::Acquire);
            }
            if (spins & 63) == 0 && st.aborted.load(Ordering::Acquire) {
                return false;
            }
            std::hint::spin_loop();
        }
        st.park(next_sense)
    }
}

/// Claims and runs tasks of the current job until none is left. Returns the
/// first panic of a task this thread ran; every panic also sets `panicked`
/// before its task counts as done, so the caller sees it.
fn run_tasks(s: &Shared) -> Option<Box<dyn Any + Send>> {
    let mut first_panic = None;
    let mut word = s.claim.load(Ordering::Acquire);
    loop {
        let (tasks, next) = ((word >> 16) & 0xFFFF, word & 0xFFFF);
        if next >= tasks {
            return first_panic;
        }
        if let Err(current) =
            s.claim
                .compare_exchange_weak(word, word + 1, Ordering::Acquire, Ordering::Acquire)
        {
            word = current;
            continue;
        }
        // SAFETY: the claim succeeded on a word that the job's caller published
        // after it stored `job`, and that caller returns only after this task
        // counts in `done`, so the job and its closure are alive.
        let run = unsafe { &*(*s.job.load(Ordering::Acquire)).run };
        if let Err(panic) = catch_unwind(AssertUnwindSafe(|| run(next as usize))) {
            s.panicked.store(true, Ordering::Relaxed);
            first_panic.get_or_insert(panic);
        }
        s.done.fetch_add(1, Ordering::Release);
        word = s.claim.load(Ordering::Acquire);
    }
}

/// `domain`: the cores to go back to after a park (Android only).
#[cfg_attr(not(target_os = "android"), allow(unused_variables))]
fn work(s: &Shared, index: usize, domain: usize) {
    INSIDE.set(true);
    PLACE.set(index + 1);
    // A fixed start, so a worker that starts late still sees the first job.
    let mut seen = 0;
    let mut seen_collect = 0u64;
    loop {
        let wanted = s.collect_gen.load(Ordering::Acquire);
        if wanted != seen_collect {
            seen_collect = wanted;
            collect_local();
        }
        if index + 1 >= s.active.load(Ordering::Acquire) {
            let mut lock = s.lock.lock();
            while index + 1 >= s.active.load(Ordering::Acquire)
                && s.collect_gen.load(Ordering::SeqCst) == seen_collect
            {
                s.wake.wait(&mut lock);
            }
            if index + 1 >= s.active.load(Ordering::Acquire) {
                continue;
            }
        }
        let mut idle_since = Instant::now();
        let mut spins = 0u32;
        let mut has_job = false;
        loop {
            let generation = s.generation.load(Ordering::Acquire);
            if generation != seen {
                seen = generation;
                has_job = true;
                break;
            }
            if s.collect_gen.load(Ordering::Acquire) != seen_collect {
                break;
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(256)
                && (s.rest.load(Ordering::Relaxed) == seen || idle_since.elapsed() > SPIN_FOR)
            {
                let mut lock = s.lock.lock();
                s.parked.fetch_add(1, Ordering::SeqCst);
                while s.generation.load(Ordering::SeqCst) == seen
                    && s.collect_gen.load(Ordering::SeqCst) == seen_collect
                {
                    s.wake.wait(&mut lock);
                }
                s.parked.fetch_sub(1, Ordering::SeqCst);
                // Android resets the affinity of every thread of an app that
                // moves to another cpuset. A parked worker starts a read,
                // and gets its cores back here, once per read.
                #[cfg(target_os = "android")]
                set_affinity(domain);
                idle_since = Instant::now();
            } else {
                std::hint::spin_loop();
            }
        }
        if has_job {
            // A late worker finds a later job or no task left: both are safe.
            // Its panics are in `panicked` for the caller.
            let _ = run_tasks(s);
        }
    }
}

/// The teams a process may start: one per spread of `cpu::Spread`, and one
/// for the second of two calls that run at once. A process that runs
/// Parakeet and Whisper gets both of the first; each parks when idle.
pub const TEAMS: usize = super::Spread::TEAMS + 1;
static TEAM: [OnceLock<Team>; TEAMS] = [const { OnceLock::new() }; TEAMS];

thread_local! {
    static ENTER_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The processors this thread could use before `enter`, and whether
    /// `switch` has pinned it since.
    static BEFORE: Cell<(usize, bool)> = const { Cell::new((0, false)) };
}

/// Runs the calling thread's steps on team `slot`, pinned to its L3 domain,
/// until the guard drops. The first call starts the team.
pub fn enter(slot: usize) -> Entered {
    let depth_before = ENTER_DEPTH.get();
    ENTER_DEPTH.set(depth_before + 1);
    if depth_before == 0 {
        BEFORE.set((thread_mask(), false));
    }
    let previous = CURRENT.replace(slot);
    // When switching to a different team inside an outer `enter` (e.g. from an
    // AllCores encoder into a OneCache decoder), immediately park the team we
    // are leaving so its workers do not spin for SPIN_FOR on overlapping cores.
    if depth_before > 0 && previous != slot {
        if let Some(prev_team) = TEAM[previous].get() {
            let ended = prev_team.shared.generation.load(Ordering::Relaxed);
            prev_team.shared.rest.store(ended, Ordering::Relaxed);
        }
    }
    let team = team();
    team.choose_domain(slot);
    // Before `set_affinity` below: a new thread may use the cores of the
    // process's cpuset.
    #[cfg(target_os = "android")]
    team.fit_to(thread_mask());
    let domain = team.domain.load(Ordering::Relaxed);
    // On multi-group Windows (`pin_group = Some`), workers are pinned to the
    // selected L3 domain via `SetThreadGroupAffinity`, while the host's calling
    // thread keeps its default Windows 11 multi-group affinity (calling
    // `SetThreadGroupAffinity` on it would irreversibly restrict it to one group).
    // On Linux and Android, always save/restore the full 16-word CPU list so a
    // caller whose prior affinity included CPUs >= 64 is restored completely.
    let (affinity, affinity_cpus) = if team.pin_group.is_some() {
        (0, Vec::new())
    } else if !team.pin_cpus.is_empty() {
        (0, set_affinity_cpus(&team.pin_cpus))
    } else if cfg!(any(target_os = "linux", target_os = "android")) && domain != 0 {
        let cpus: Vec<usize> = (0..usize::BITS as usize)
            .filter(|&bit| (domain >> bit) & 1 == 1)
            .collect();
        (0, set_affinity_cpus(&cpus))
    } else {
        (set_affinity(domain), Vec::new())
    };
    Entered {
        previous,
        throttle: keep_full_speed(),
        affinity,
        affinity_cpus,
        priority: set_priority(ABOVE_NORMAL),
        ideal: set_ideal(ideal_cpu(domain, &team.core_cpus, 0, team.workers + 1)),
    }
}

/// Puts the calling thread, which is inside `enter`, on team `slot`. The guard
/// of `enter` restores what the thread had before.
pub(super) fn switch(slot: usize) {
    if CURRENT.replace(slot) == slot {
        return;
    }
    let team = team();
    team.choose_domain(slot);
    let domain = team.domain.load(Ordering::Relaxed);
    let (all, _) = BEFORE.get();
    set_affinity(if domain == 0 { all } else { domain });
    BEFORE.set((all, true));
    set_ideal(ideal_cpu(domain, &team.core_cpus, 0, team.workers + 1));
}

/// Parks the workers of the calling thread's team until its next step: another
/// call, which can be on the other team, runs first.
pub(crate) fn rest() {
    if let Some(team) = TEAM[CURRENT.get()].get() {
        let ended = team.shared.generation.load(Ordering::Relaxed);
        team.shared.rest.store(ended, Ordering::Relaxed);
    }
}

/// The caller's previous team, power throttling (`None`: nothing to
/// restore), affinity mask (0: nothing to restore), multi-word affinity list,
/// priority, and ideal processor (`None`: nothing to restore).
pub struct Entered {
    previous: usize,
    throttle: Option<Throttle>,
    affinity: usize,
    affinity_cpus: Vec<usize>,
    priority: Option<Priority>,
    ideal: Option<u32>,
}

impl Drop for Entered {
    fn drop(&mut self) {
        let depth = ENTER_DEPTH.get().saturating_sub(1);
        ENTER_DEPTH.set(depth);
        // Park workers when the outermost `enter` ends or when returning to a
        // different team so the departing team does not spin during the next phase.
        let leaving = CURRENT.get();
        if depth == 0 || leaving != self.previous {
            if let Some(team) = TEAM[leaving].get() {
                let ended = team.shared.generation.load(Ordering::Relaxed);
                team.shared.rest.store(ended, Ordering::Relaxed);
            }
        }
        set_ideal(self.ideal);
        if let Some(priority) = self.priority {
            set_priority(priority);
        }
        if !self.affinity_cpus.is_empty() {
            set_affinity_cpus(&self.affinity_cpus);
        } else {
            set_affinity(self.affinity);
        }
        // `enter` on all cores pins nothing, so it has no mask to restore.
        if let (0, (all, true)) = (depth, BEFORE.get()) {
            set_affinity(all);
        }
        if let Some(throttle) = self.throttle {
            set_throttle(throttle);
        }
        CURRENT.set(self.previous);
    }
}

/// Prefer one logical CPU per physical core, including single-threaded
/// cores. Only guess the SMT stride if no topology covers this domain.
/// A raised thread preempts lower-priority work only on its ideal or last
/// processor. Sharing an ideal can cost the team a time slice per step.
fn ideal_cpu(domain: usize, core_cpus: &[u32], index: usize, threads: usize) -> Option<u32> {
    // The caller enters on every transcription. Avoid copying the CPU list.
    if domain == 0 && !core_cpus.is_empty() {
        return Some(core_cpus[index % core_cpus.len()]);
    }
    if domain != 0 {
        let mut eligible = core_cpus
            .iter()
            .copied()
            .filter(|&cpu| cpu < usize::BITS && (domain >> cpu) & 1 == 1);
        let count = eligible.clone().count();
        if count != 0 {
            return eligible.nth(index % count);
        }
    }
    let mask = if domain != 0 { domain } else { process_mask() };
    let cpus: Vec<u32> = (0..usize::BITS)
        .filter(|bit| mask >> bit & 1 == 1)
        .collect();
    if cpus.is_empty() {
        return None;
    }
    let stride = if cpus.len() >= 2 * threads { 2 } else { 1 };
    Some(cpus[(index * stride) % cpus.len()])
}

/// The time one processor spent, in the system's ticks.
#[derive(Clone, Copy)]
struct CpuTimes {
    busy: i64,
    total: i64,
}

/// What one look at the processors saw.
struct Look {
    at: Instant,
    /// One entry per processor, in processor order.
    processors: Vec<CpuTimes>,
    /// The CPU time of this process up to the look, in the system's ticks.
    own: i64,
}

/// The fraction of the processors of `domain` that were busy between the
/// two looks, without `own` ticks of them (the work of this process). Each
/// list holds one entry per processor, in processor order.
fn busy_fraction(before: &[CpuTimes], after: &[CpuTimes], domain: usize, own: i64) -> f64 {
    let (mut busy, mut total) = (-own, 0);
    for (cpu, (first, last)) in before.iter().zip(after).enumerate() {
        if cpu < usize::BITS as usize && domain >> cpu & 1 == 1 {
            busy += last.busy - first.busy;
            total += last.total - first.total;
        }
    }
    if total > 0 {
        busy.max(0) as f64 / total as f64
    } else {
        0.0
    }
}

/// The CPU time of this process, all threads, in the ticks of `cpu_times`
/// (100 ns); 0 when the system does not say.
#[cfg(windows)]
fn process_time() -> i64 {
    use windows::Win32::Foundation::FILETIME;
    use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let ticks =
        |time: FILETIME| (i64::from(time.dwHighDateTime) << 32) | i64::from(time.dwLowDateTime);
    let (mut created, mut ended) = (FILETIME::default(), FILETIME::default());
    let (mut kernel, mut user) = (FILETIME::default(), FILETIME::default());
    // SAFETY: the pseudo handle names this process, and the four pointers
    // name locals that live through the call.
    let known = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut ended,
            &mut kernel,
            &mut user,
        )
    };
    match known {
        Ok(()) => ticks(kernel) + ticks(user),
        Err(_) => 0,
    }
}

#[cfg(not(windows))]
fn process_time() -> i64 {
    0
}

/// The time of each processor of this processor group, or `None` when the
/// system does not say. Without it a team stays on its first domain.
#[cfg(windows)]
fn cpu_times() -> Option<Vec<CpuTimes>> {
    /// SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION. `kernel` includes `idle`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Performance {
        idle: i64,
        kernel: i64,
        user: i64,
        dpc: i64,
        interrupt: i64,
        interrupts: u32,
    }
    /// SystemProcessorPerformanceInformation.
    const PROCESSOR_PERFORMANCE: u32 = 8;
    #[link(name = "ntdll")]
    extern "system" {
        fn NtQuerySystemInformation(
            class: u32,
            info: *mut std::ffi::c_void,
            length: u32,
            returned: *mut u32,
        ) -> i32;
    }
    let mut info = [Performance::default(); usize::BITS as usize];
    let mut returned = 0u32;
    // SAFETY: `info` holds the length given, and both pointers name locals
    // that live through the call. The call fills whole entries.
    let status = unsafe {
        NtQuerySystemInformation(
            PROCESSOR_PERFORMANCE,
            info.as_mut_ptr().cast(),
            std::mem::size_of_val(&info) as u32,
            &mut returned,
        )
    };
    if status < 0 {
        return None;
    }
    let count = returned as usize / std::mem::size_of::<Performance>();
    Some(
        info[..count]
            .iter()
            .map(|cpu| CpuTimes {
                busy: cpu.kernel + cpu.user - cpu.idle,
                total: cpu.kernel + cpu.user,
            })
            .collect(),
    )
}

#[cfg(not(windows))]
fn cpu_times() -> Option<Vec<CpuTimes>> {
    None
}

/// Puts a worker on `domain`. It needs no wake: a parked worker starts there,
/// and a running one moves at once.
#[cfg(windows)]
fn pin_thread(thread: &JoinHandle<()>, domain: usize, ideal: Option<u32>) {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::Threading::{SetThreadAffinityMask, SetThreadIdealProcessor};
    let handle = HANDLE(thread.as_raw_handle());
    // SAFETY: the `JoinHandle` keeps the thread's handle open through both
    // calls, and neither call takes a pointer. A failed call leaves the
    // thread where it was, which only costs speed.
    unsafe {
        SetThreadAffinityMask(handle, domain);
        if let Some(ideal) = ideal {
            SetThreadIdealProcessor(handle, ideal);
        }
    }
}

#[cfg(not(windows))]
fn pin_thread(_thread: &JoinHandle<()>, _domain: usize, _ideal: Option<u32>) {}

/// The processors this process may run on (0 when unknown).
#[cfg(windows)]
pub(super) fn process_mask() -> usize {
    use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut process, mut system) = (0usize, 0usize);
    // SAFETY: both pointers name locals that live through the call.
    match unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } {
        Ok(()) => process,
        Err(_) => 0,
    }
}

/// Linux and Android: allowed CPU ids of this process/thread (up to 1024 CPUs),
/// or `None` when the kernel call fails.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(super) fn process_cpus() -> Option<Vec<usize>> {
    extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut usize) -> i32;
    }
    const WORDS: usize = 16;
    let mut words = [0usize; WORDS];
    let bytes = WORDS * std::mem::size_of::<usize>();
    // SAFETY: pid 0 names the calling thread and `words` holds `bytes` bytes.
    if unsafe { sched_getaffinity(0, bytes, words.as_mut_ptr()) } != 0 {
        return None;
    }
    let mut cpus = Vec::new();
    for (w, &word) in words.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            cpus.push(w * usize::BITS as usize + bit);
            bits &= bits - 1;
        }
    }
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(super) fn process_mask() -> usize {
    let Some(cpus) = process_cpus() else {
        return 0;
    };
    if cpus.iter().any(|&cpu| cpu >= usize::BITS as usize) {
        return 0;
    }
    cpus.into_iter()
        .fold(0usize, |mask, cpu| mask | (1usize << cpu))
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
pub(super) fn process_mask() -> usize {
    0
}

/// Sets this thread's ideal processor and returns the previous one; `None`
/// for `None` or when the call failed.
#[cfg(windows)]
fn set_ideal(cpu: Option<u32>) -> Option<u32> {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadIdealProcessor};
    // SAFETY: the pseudo handle names the calling thread; the call takes no pointer.
    let previous = unsafe { SetThreadIdealProcessor(GetCurrentThread(), cpu?) };
    (previous != u32::MAX).then_some(previous)
}

#[cfg(not(windows))]
fn set_ideal(_cpu: Option<u32>) -> Option<u32> {
    None
}

#[cfg(not(target_vendor = "apple"))]
type Priority = i32;
#[cfg(target_vendor = "apple")]
type Priority = (u32, i32);

/// THREAD_PRIORITY_ABOVE_NORMAL. A thread that holds a task delays its step
/// until it runs again; at normal priority, a build on every core paused
/// team threads for hundreds of ms per take. The team parks when idle, so
/// the priority costs other programs nothing then.
#[cfg(not(target_vendor = "apple"))]
const ABOVE_NORMAL: Priority = 1;

/// macOS/iOS: QOS_CLASS_USER_INTERACTIVE (relative priority 0), the class Apple
/// OSes keep on the performance cores. At the default class a team thread can
/// run on an efficiency core, and every step then waits for it.
#[cfg(target_vendor = "apple")]
const ABOVE_NORMAL: Priority = (0x21, 0);

/// The power throttling of a thread: the control mask and the state mask
/// of `THREAD_POWER_THROTTLING_STATE`.
#[derive(Clone, Copy)]
#[cfg_attr(not(windows), allow(dead_code))]
struct Throttle(u32, u32);

/// Keeps the calling thread out of Windows power throttling, and returns
/// the state it had (`None` when the system does not say: nothing to
/// restore). An app in the background counts as low importance: Windows can
/// lower the clock of its threads, and on a hybrid CPU move them to the slow
/// cores, and every step then waits for them. The state stays with the
/// thread: a team thread keeps it (it only runs while there is work), and
/// the caller's thread gets its own state back when its `Entered` drops.
#[cfg(windows)]
fn keep_full_speed() -> Option<Throttle> {
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetThreadInformation, ThreadPowerThrottling,
        THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        THREAD_POWER_THROTTLING_STATE,
    };
    let mut before = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: 0,
        StateMask: 0,
    };
    // SAFETY: the pseudo handle names the calling thread, and `before` lives
    // through the call with the size given. A failed call leaves it as it is.
    let known = unsafe {
        GetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            std::ptr::from_mut(&mut before).cast(),
            std::mem::size_of_val(&before) as u32,
        )
    }
    .is_ok();
    set_throttle(Throttle(THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0));
    known.then_some(Throttle(before.ControlMask, before.StateMask))
}

#[cfg(windows)]
fn set_throttle(Throttle(control, state): Throttle) {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadInformation, ThreadPowerThrottling,
        THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_STATE,
    };
    let state = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: control,
        StateMask: state,
    };
    // SAFETY: the pseudo handle names the calling thread, and `state` lives
    // through the call with the size given. A failed call changes nothing.
    let _ = unsafe {
        SetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            std::ptr::from_ref(&state).cast(),
            std::mem::size_of_val(&state) as u32,
        )
    };
}

#[cfg(not(windows))]
fn keep_full_speed() -> Option<Throttle> {
    None
}

#[cfg(not(windows))]
fn set_throttle(_throttle: Throttle) {}

/// Sets this thread's priority and returns the previous one; `None` when
/// the thread already had it, or the call failed.
#[cfg(windows)]
fn set_priority(priority: i32) -> Option<i32> {
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY,
    };
    // SAFETY: the pseudo handle names the calling thread; neither call takes a pointer.
    unsafe {
        let previous = GetThreadPriority(GetCurrentThread());
        if previous == priority {
            return None;
        }
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY(priority)).ok()?;
        Some(previous)
    }
}

/// macOS: the same with the thread's QoS class (`(qos_class_t, relative)`).
/// A thread may set its own class without privileges, and restoring keeps
/// the caller's original relative priority.
#[cfg(target_vendor = "apple")]
fn set_priority((class, relative): Priority) -> Option<Priority> {
    extern "C" {
        fn pthread_get_qos_class_np(
            thread: libc::pthread_t,
            class: *mut u32,
            relative: *mut i32,
        ) -> i32;
        fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
    }
    // QOS_CLASS_DEFAULT: what an unspecified class (0) restores to; macOS
    // refuses to set 0.
    const DEFAULT: u32 = 0x15;
    let (mut previous, mut prev_relative) = (0u32, 0i32);
    // SAFETY: `pthread_self` names the calling thread; both pointers name
    // locals that live through the call.
    unsafe {
        if pthread_get_qos_class_np(libc::pthread_self(), &mut previous, &mut prev_relative) != 0 {
            return None;
        }
        if (previous == class && prev_relative == relative)
            || pthread_set_qos_class_self_np(class, relative) != 0
        {
            return None;
        }
    }
    let restored = if previous == 0 { DEFAULT } else { previous };
    Some((restored, prev_relative))
}

/// Raising a thread's priority needs privileges on Linux and Android.
#[cfg(not(any(windows, target_vendor = "apple")))]
fn set_priority(_priority: Priority) -> Option<Priority> {
    None
}

/// Sets this thread's affinity mask and returns the previous one. A mask of
/// 0 changes nothing and returns 0.
#[cfg(windows)]
fn set_affinity(mask: usize) -> usize {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
    if mask == 0 {
        return 0;
    }
    // SAFETY: the pseudo handle names the calling thread. A mask outside the
    // process mask fails, returns 0, and leaves the thread as it was.
    unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) }
}

/// Windows: pins a worker thread to processor group `group` and mask `mask`.
#[cfg(windows)]
fn set_group_affinity(group: u16, mask: usize) {
    use windows::Win32::System::SystemInformation::GROUP_AFFINITY;
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadGroupAffinity};
    if mask == 0 {
        return;
    }
    let next = GROUP_AFFINITY {
        Mask: mask,
        Group: group,
        Reserved: [0; 3],
    };
    // SAFETY: the pseudo handle names the calling worker thread and `next` is local.
    let _ = unsafe { SetThreadGroupAffinity(GetCurrentThread(), &next, None) };
}

#[cfg(not(windows))]
fn set_group_affinity(_group: u16, _mask: usize) {}

/// Linux and Android: pins a worker thread to `mask` with a 16-word
/// `sched_setaffinity` buffer (up to 1024 CPUs) so hosts with >64 CPUs never
/// reject a 1-word buffer with `EINVAL`. Callers use `set_affinity_cpus` so
/// their full prior CPU set (including CPUs >= 64) is saved and restored.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn set_affinity(mask: usize) -> usize {
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const usize) -> i32;
    }
    const WORDS: usize = 16;
    if mask == 0 {
        return 0;
    }
    let bytes = WORDS * std::mem::size_of::<usize>();
    let mut next = [0usize; WORDS];
    next[0] = mask;
    // SAFETY: pid 0 is the calling thread and `next` holds `bytes` bytes.
    let _ = unsafe { sched_setaffinity(0, bytes, next.as_ptr()) };
    0
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
fn set_affinity(_mask: usize) -> usize {
    0
}

/// Linux and Android: pins the calling thread to an arbitrary CPU id list (up
/// to 1024 CPUs) and returns its previous allowed CPUs.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn set_affinity_cpus(cpus: &[usize]) -> Vec<usize> {
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const usize) -> i32;
    }
    const WORDS: usize = 16;
    if cpus.is_empty() {
        return Vec::new();
    }
    let Some(previous) = process_cpus() else {
        return Vec::new();
    };
    let mut words = [0usize; WORDS];
    let mut set = false;
    for &cpu in cpus {
        let (word, bit) = (cpu / usize::BITS as usize, cpu % usize::BITS as usize);
        if word < WORDS {
            words[word] |= 1usize << bit;
            set = true;
        }
    }
    if !set {
        return Vec::new();
    }
    let bytes = WORDS * std::mem::size_of::<usize>();
    // SAFETY: pid 0 names the calling thread and `words` holds `bytes` bytes.
    if unsafe { sched_setaffinity(0, bytes, words.as_ptr()) } != 0 {
        return Vec::new();
    }
    previous
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn set_affinity_cpus(_cpus: &[usize]) -> Vec<usize> {
    Vec::new()
}

/// The processors the calling thread may run on, 0 when unknown. A host can
/// have pinned it to fewer than the process has.
#[cfg(windows)]
fn thread_mask() -> usize {
    use windows::Win32::System::SystemInformation::GROUP_AFFINITY;
    use windows::Win32::System::Threading::{GetCurrentThread, GetThreadGroupAffinity};
    let mut own = GROUP_AFFINITY::default();
    // SAFETY: the pseudo handle names the calling thread and `own` is local.
    match unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut own) }.as_bool() {
        true => own.Mask,
        false => 0,
    }
}

/// The processors the calling thread may run on, 0 when unknown. On Android,
/// for a thread that did not set its own, that is the app's cpuset now.
#[cfg(not(windows))]
pub(super) fn thread_mask() -> usize {
    process_mask()
}

fn collect_local() {
    super::fgemm::release_scratch();
    super::int8::release_scratch();
    super::kernels::release_scratch();
    crate::layers::release_scratch();
    crate::models::release_scratch();
    // SAFETY: mi_collect only walks mimalloc's own free lists on this thread.
    unsafe { libmimalloc_sys::mi_collect(true) };
}

/// Asks the calling thread and every started team's workers to return freed
/// mimalloc pages to the OS without acquiring `submit` or blocking on a spin
/// barrier. Running workers collect when they next become idle; parked workers
/// wake briefly, collect, and return to sleep.
pub fn request_collect() {
    collect_local();
    for team in TEAM.iter().filter_map(OnceLock::get) {
        let s = &*team.shared;
        s.collect_gen.fetch_add(1, Ordering::SeqCst);
        // Always notify under `s.lock` so both active parked workers and
        // inactive sleeping workers wake, run `mi_collect(true)`, and return
        // to sleep. `request_collect` is only called on idle or after load.
        let _lock = s.lock.lock();
        s.wake.notify_all();
    }
}

/// The calling thread's team, which its first use starts.
fn team() -> &'static Team {
    let slot = CURRENT.get();
    TEAM[slot].get_or_init(|| Team::new(slot, super::slot_config(slot)))
}

/// Floats per task for element-wise and row-norm passes: keeps small decoder
/// batches (e.g. 5 x 384) inline while capping task counts on large encoders.
pub(crate) const ELEMENTWISE_CHUNK: usize = 4096;

/// Rows per parallel task: keeps small batches (`<= ELEMENTWISE_CHUNK` floats)
/// inline while capping large encoders to `2 * threads` (`4 * threads` on
/// heterogeneous CPUs) instead of hundreds of fine-grained tasks.
pub(crate) fn balanced_rows(rows: usize, row_len: usize) -> usize {
    let total = rows.saturating_mul(row_len);
    if total <= ELEMENTWISE_CHUNK {
        return rows.max(1);
    }
    let threads = threads().max(1);
    let target = if is_heterogeneous() {
        4 * threads
    } else {
        2 * threads
    };
    let min_rows = (ELEMENTWISE_CHUNK / row_len.max(1)).max(1);
    rows.div_ceil(target).max(min_rows)
}

/// Chunk size (a multiple of `align`) that caps elementwise passes to `2 * threads`
/// (`4 * threads` on heterogeneous CPUs) while keeping small buffers inline.
pub(crate) fn balanced_chunk(len: usize, align: usize) -> usize {
    let align = align.max(1);
    if len <= ELEMENTWISE_CHUNK.max(align) {
        return len.max(align);
    }
    let threads = threads().max(1);
    let target = if is_heterogeneous() {
        4 * threads
    } else {
        2 * threads
    };
    let blocks = len.div_ceil(align);
    blocks.div_ceil(target).max(1) * align
}

/// Active threads on the current team (respects Android cpuset reductions).
pub fn threads() -> usize {
    team().shared.active.load(Ordering::Relaxed).max(1)
}

/// Gives the steps of the current team to this many of its threads, until the guard drops.
#[cfg(all(feature = "gpu", target_vendor = "apple"))]
pub(crate) fn use_threads(count: usize) -> UseThreads<'static> {
    team().use_threads(count)
}

#[cfg(any(test, all(feature = "gpu", target_vendor = "apple")))]
pub(crate) struct UseThreads<'a> {
    team: &'a Team,
    before: usize,
}

#[cfg(any(test, all(feature = "gpu", target_vendor = "apple")))]
impl Drop for UseThreads<'_> {
    fn drop(&mut self) {
        self.team.set_active(self.before);
    }
}

/// Upper bound on participants in any `persistent_run` on the current team.
pub(crate) fn max_threads() -> usize {
    team().workers + 1
}

/// True when the current team spans cores with meaningfully different speeds
/// (e.g. Intel hybrid P+E, Apple M5 Pro/Max Super+Performance, ARM big.LITTLE).
pub fn is_heterogeneous() -> bool {
    team().heterogeneous
}

/// True on a thread that runs a task of a job: a step there runs inline.
#[cfg(feature = "profile")]
pub fn inside() -> bool {
    INSIDE.get()
}

pub fn for_each(tasks: usize, run: impl Fn(usize) + Sync) {
    // A step inside a task (on a worker or the caller) runs inline.
    if INSIDE.get() {
        (0..tasks).for_each(run);
        return;
    }
    team().for_each(tasks, &run);
}

/// `for_each` for a product that a decoder repeats in each step: a thread
/// starts with the tasks it had in the last step, whose weights the L3 cache
/// of its domain still holds, then takes what its neighbours have left.
pub(crate) fn for_each_again(tasks: usize, run: impl Fn(usize) + Sync) {
    const MOST: usize = 64;
    let threads = threads();
    // In one L3 domain every thread finds the weights as near: Moonshine tiny
    // took 1 % more time there with its own share first.
    let one_domain = CURRENT.get() != super::Spread::AllCores.slot();
    if INSIDE.get() || one_domain || threads <= 1 || threads > MOST || tasks <= 1 {
        return for_each(tasks, run);
    }
    let queues = [const { Queue(AtomicUsize::new(0)) }; MOST];
    for_each(threads, |_| {
        let place = PLACE.get();
        for shift in 0..threads {
            let owner = (place + shift) % threads;
            let first = owner * tasks / threads;
            let share = (owner + 1) * tasks / threads - first;
            while let Some(task) = claim(&queues[owner].0, share) {
                run(first + task);
            }
        }
    });
}

/// True unless `TRIT_CPU_MEGA` is set to `0` or `false` (cached once per process).
pub(crate) fn persistent_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("TRIT_CPU_MEGA")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    })
}

/// Runs `run` across all active participants of the current team inside a
/// single job dispatch, synchronizing phases through [`Worker::barrier`]
/// instead of re-entering the team's submission mutex and atomic work queue.
/// Nested calls inside an active job run inline with a single participant.
pub(crate) fn persistent_run(run: impl Fn(&Worker<'_>) + Sync) {
    persistent(None, run);
}

/// [`persistent_run`] for a step that repeats, as for each token of a decoder.
/// `pace` keeps what the steps before it measured.
pub(crate) fn persistent_step(pace: &Pace, run: impl Fn(&Worker<'_>) + Sync) {
    persistent(Some(pace), run);
}

fn persistent(pace: Option<&Pace>, run: impl Fn(&Worker<'_>) + Sync) {
    if INSIDE.get() {
        let worker = Worker::single();
        run(&worker);
        return;
    }
    team().persistent_run(pace.map(|pace| pace.of(CURRENT.get())), &run);
}

/// A clock for parts of a step: 10 ns to read, where `Instant` takes 25.
#[inline(always)]
fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every x86-64 CPU has this instruction.
    return unsafe { std::arch::x86_64::_rdtsc() };
    #[cfg(target_arch = "aarch64")]
    {
        let ticks: u64;
        // SAFETY: reads a counter that user code can read on every system.
        unsafe {
            std::arch::asm!("mrs {}, cntvct_el0", out(reg) ticks, options(nomem, nostack));
        }
        ticks
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
}

/// The next piece of `total` that no participant of a `persistent_run` phase
/// took yet. A participant that lost its core holds one piece, not a fixed
/// share of the phase.
pub(crate) fn claim(next: &AtomicUsize, total: usize) -> Option<usize> {
    let piece = next.fetch_add(1, Ordering::Relaxed);
    (piece < total).then_some(piece)
}

/// A counter of claimed pieces on its own cache line.
#[repr(align(64))]
struct Queue(AtomicUsize);

/// Hands out the work of the phases of one `persistent_run`. A participant
/// starts with its own units, from a counter that no other one touches, then
/// takes what the others have left. With one counter for all, every piece
/// moved a cache line between the cores: the encoder of Parakeet Redux took
/// 10 % more time on clips of 3 s, whose pieces are the shortest.
pub(crate) struct Homes {
    /// The queues of a phase, one for each participant, and those of the
    /// phase after it: a participant clears its queue one phase ahead.
    queues: [Vec<Queue>; 2],
}

impl Homes {
    pub(crate) fn new() -> Self {
        let queues = || {
            (0..max_threads())
                .map(|_| Queue(AtomicUsize::new(0)))
                .collect()
        };
        Self {
            queues: [queues(), queues()],
        }
    }

    /// The work of phase `phase`, which every participant counts for itself.
    /// A barrier must lie between two phases.
    pub(crate) fn phase(&self, worker: &Worker<'_>, phase: &Cell<usize>) -> Shares<'_> {
        let number = phase.get();
        phase.set(number + 1);
        let (rank, count) = (worker.rank(), worker.count());
        self.queues[(number + 1) % 2][rank]
            .0
            .store(0, Ordering::Relaxed);
        Shares {
            queues: &self.queues[number % 2][..count],
            rank,
        }
    }
}

/// One participant's view of the work of a phase.
#[derive(Clone, Copy)]
pub(crate) struct Shares<'a> {
    queues: &'a [Queue],
    rank: usize,
}

impl<'a> Shares<'a> {
    /// Pieces for each participant: the wait at the end of a phase is at most
    /// the last piece.
    const EACH: usize = 8;

    fn of(&self, rank: usize, units: usize) -> std::ops::Range<usize> {
        let count = self.queues.len();
        rank * units / count..(rank + 1) * units / count
    }

    /// The pieces of `units` columns over `frames` rows. With two or three
    /// units for each participant, one that loses its core for a moment holds
    /// the last unit while the others wait: 26 to 32 % of the two largest
    /// phases of the FastConformer encoder with 32 units on 16 threads. So
    /// the frames are cut too, at `least` rows or more: a piece reads the
    /// weights of its unit again, so the fewer bytes they have, the shorter
    /// it may be. All units come once before any comes again.
    pub(crate) fn pieces(self, units: usize, frames: usize, least: usize) -> Pieces<'a> {
        let cuts = (Self::EACH * self.queues.len()).div_ceil(units.max(1));
        // Tiles take 6 rows.
        self.cut(
            units,
            frames,
            frames.div_ceil(cuts).next_multiple_of(6).max(least),
        )
    }

    /// `pieces` of `step` rows. For many frames: the rows of a piece and the
    /// weights of a participant's own units then stay in its L2 cache.
    pub(crate) fn cut(self, units: usize, frames: usize, step: usize) -> Pieces<'a> {
        Pieces {
            shares: self,
            shift: 0,
            units,
            frames,
            step: step.max(1),
        }
    }

    /// `tasks` pieces with no frames to cut.
    pub(crate) fn tasks(self, tasks: usize) -> impl Iterator<Item = usize> + 'a {
        self.pieces(tasks, 1, 1).map(|(task, _)| task)
    }
}

/// The pieces that a participant gets: its own, then what others have left.
pub(crate) struct Pieces<'a> {
    shares: Shares<'a>,
    shift: usize,
    units: usize,
    frames: usize,
    step: usize,
}

impl Iterator for Pieces<'_> {
    type Item = (usize, std::ops::Range<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        let count = self.shares.queues.len();
        let cuts = self.frames.div_ceil(self.step);
        while self.shift < count {
            let owner = (self.shares.rank + self.shift) % count;
            let units = self.shares.of(owner, self.units);
            let queue = &self.shares.queues[owner].0;
            // Look first: a claim takes the cache line from its owner.
            if queue.load(Ordering::Relaxed) < units.len() * cuts {
                if let Some(piece) = claim(queue, units.len() * cuts) {
                    let first = piece / units.len() * self.step;
                    return Some((
                        units.start + piece % units.len(),
                        first..(first + self.step).min(self.frames),
                    ));
                }
            }
            self.shift += 1;
        }
        None
    }
}

/// A buffer that parallel tasks write in disjoint ranges.
pub struct SendPtr<T>(*mut T);
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
// SAFETY: every task touches its own disjoint range.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: as for `Send`: a task only reaches its own range, so no element is shared.
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    pub fn new(data: &mut [T]) -> Self {
        Self(data.as_mut_ptr())
    }

    #[inline(always)]
    pub(crate) fn as_mut_ptr(&self) -> *mut T {
        self.0
    }

    /// # Safety
    /// The range must be inside the buffer, no thread may write to it
    /// concurrently, and the buffer must outlive the returned slice.
    #[inline(always)]
    pub(crate) unsafe fn slice<'a>(&self, start: usize, len: usize) -> &'a [T] {
        std::slice::from_raw_parts(self.0.add(start), len)
    }

    /// # Safety
    /// The range must be inside the buffer, no other task may use it at the
    /// same time, and the buffer must outlive the returned slice.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice_mut<'a>(&self, start: usize, len: usize) -> &'a mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(start), len)
    }
}

pub fn chunks_mut<T: Send>(data: &mut [T], chunk: usize, run: impl Fn(usize, &mut [T]) + Sync) {
    let (len, ptr) = (data.len(), SendPtr::new(data));
    let chunk = chunk.max(1);
    for_each(len.div_ceil(chunk), |index| {
        let start = index * chunk;
        let end = (start + chunk).min(len);
        // SAFETY: chunks are disjoint and inside `data`, which outlives this call.
        let slice = unsafe { ptr.slice_mut(start, end - start) };
        run(index, slice);
    });
}

pub fn map<T: Send>(tasks: usize, run: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut slots: Vec<Option<T>> = (0..tasks).map(|_| None).collect();
    chunks_mut(&mut slots, 1, |index, slot| slot[0] = Some(run(index)));
    slots
        .into_iter()
        .map(|slot| slot.expect("every task ran"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ideal_processors_follow_core_order_even_for_small_teams() {
        let cpus = [4, 5, 6, 7, 0, 1, 2, 3];
        let ideals = |domain, threads| {
            (0..threads)
                .map(|i| ideal_cpu(domain, &cpus, i, threads).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(ideals(0, 4), [4, 5, 6, 7]);
        assert_eq!(ideals(0, 8), cpus);
        assert_eq!(ideals(0b0110_0010, 4), [5, 6, 1, 5]);
        assert_eq!(ideal_cpu(0b1000, &[], 0, 1), Some(3));
    }

    #[test]
    fn cuts_and_repeated_jobs_cover_their_work_once() {
        for (units, frames, least) in [(32, 250, 12), (32, 97, 96), (3, 5, 12), (200, 60, 12)] {
            let hits: Vec<AtomicUsize> = (0..units * frames).map(|_| AtomicUsize::new(0)).collect();
            let homes = Homes::new();
            persistent_run(|w| {
                let phase = Cell::new(0);
                for _ in 0..5 {
                    for (unit, rows) in homes.phase(w, &phase).pieces(units, frames, least) {
                        for row in rows {
                            hits[unit * frames + row].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    assert!(w.barrier());
                }
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 5));
        }
        for tasks in [0, 1, 5, 16, 97] {
            let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..50 {
                for_each_again(tasks, |task| {
                    hits[task].fetch_add(1, Ordering::Relaxed);
                });
            }
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 50));
        }
    }

    #[test]
    fn a_task_sees_the_team_that_runs_it() {
        use crate::{cpu, Spread};

        for spread in [Spread::OneCache, Spread::AllCores] {
            let _call = cpu::enter(spread);
            let size = threads();
            // One task for each thread at least, long enough for all to take one.
            let seen = map(4 * size, |_| {
                std::thread::sleep(Duration::from_millis(1));
                (CURRENT.get(), threads())
            });
            assert!(seen.iter().all(|s| *s == (spread.slot(), size)));
        }
    }

    #[test]
    fn a_thread_that_changed_teams_gets_its_processors_back() {
        use crate::{cpu, Spread};

        let all = thread_mask();
        // Any processor of the mask, to see a mask that stays.
        let one = all.isolate_lowest_one();
        // A host can have pinned its thread to fewer processors than the process.
        for before in [all, all ^ one] {
            if before == 0 {
                continue;
            }
            set_affinity(before);
            let call = cpu::enter(Spread::AllCores);
            switch(Spread::OneCache.slot());
            assert_eq!(CURRENT.get(), Spread::OneCache.slot());
            set_affinity(one);
            drop(call);
            let after = thread_mask();
            assert_eq!(after, before, "{after:x}, not {before:x}");
        }
        set_affinity(all);
    }

    #[test]
    fn nested_encoder_restores_decoder_team() {
        use crate::{cpu, Spread};

        let previous = CURRENT.get();
        let depth = ENTER_DEPTH.get();
        let decoder = cpu::enter(Spread::OneCache);
        let encode = || {
            let _encoder = cpu::enter(Spread::AllCores);
            assert_eq!(CURRENT.get(), Spread::AllCores.slot());
            map(8, |index| index * 2)
        };
        assert_eq!(encode(), [0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(CURRENT.get(), Spread::OneCache.slot());
        assert_eq!(map(3, |index| index + 1), [1, 2, 3]);
        drop(decoder);
        assert_eq!(CURRENT.get(), previous);
        assert_eq!(ENTER_DEPTH.get(), depth);
    }

    #[test]
    fn request_collect_does_not_block_parallel_jobs() {
        let sum = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();
        let collector = std::thread::spawn(|| {
            for _ in 0..8 {
                request_collect();
                std::thread::sleep(Duration::from_millis(2));
            }
        });
        for _ in 0..64 {
            let sum = Arc::clone(&sum);
            for_each(32, move |i| {
                sum.fetch_add(i, Ordering::Relaxed);
            });
        }
        collector.join().expect("collector thread finished");
        assert_eq!(sum.load(Ordering::Relaxed), 64 * (31 * 32 / 2));
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "request_collect must not stall parallel jobs: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn persistent_run_multi_phase_barriers_and_nesting() {
        const PHASES: usize = 256;
        const N: usize = 64;
        let mut a = vec![0u64; N];
        let mut b = vec![0u64; N];
        let pa = SendPtr::new(&mut a);
        let pb = SendPtr::new(&mut b);
        let nested_count = AtomicUsize::new(0);

        persistent_run(|w| {
            let span = w.range(N);
            for phase in 0..PHASES {
                if phase % 2 == 0 {
                    // SAFETY: each rank owns disjoint `span`; barriers separate phases.
                    let dst = unsafe { pa.slice_mut(span.start, span.len()) };
                    // SAFETY: `pb` is read-only during even phases after the prior barrier.
                    let src = unsafe { std::slice::from_raw_parts(pb.0, N) };
                    for (local, slot) in dst.iter_mut().enumerate() {
                        let i = span.start + local;
                        let prev = src[(i + N - 1) % N];
                        *slot = prev.wrapping_add((i + 1) as u64);
                    }
                } else {
                    // SAFETY: each rank owns disjoint `span`; barriers separate phases.
                    let dst = unsafe { pb.slice_mut(span.start, span.len()) };
                    // SAFETY: `pa` is read-only during odd phases after the prior barrier.
                    let src = unsafe { std::slice::from_raw_parts(pa.0, N) };
                    for (local, slot) in dst.iter_mut().enumerate() {
                        let i = span.start + local;
                        let prev = src[(i + 1) % N];
                        *slot = prev.wrapping_add(1);
                    }
                }
                if !w.barrier() {
                    return;
                }
            }
            // Nested persistent_run inside an active worker must run inline with 1 rank.
            if w.rank() == 0 {
                persistent_run(|inner| {
                    assert_eq!(inner.rank(), 0);
                    assert_eq!(inner.count(), 1);
                    assert!(inner.barrier());
                    nested_count.fetch_add(1, Ordering::Relaxed);
                });
            }
        });
        assert_eq!(nested_count.load(Ordering::Relaxed), 1);

        let mut ea = vec![0u64; N];
        let mut eb = vec![0u64; N];
        for phase in 0..PHASES {
            if phase % 2 == 0 {
                for i in 0..N {
                    ea[i] = eb[(i + N - 1) % N].wrapping_add((i + 1) as u64);
                }
            } else {
                for i in 0..N {
                    eb[i] = ea[(i + 1) % N].wrapping_add(1);
                }
            }
        }
        assert_eq!(a, ea);
        assert_eq!(b, eb);
    }

    #[test]
    fn parked_worker_wakes_on_phase_change_and_abort() {
        let state = PersistentState::new(2);
        let worker = |rank| Worker {
            rank,
            count: 2,
            local_sense: Cell::new(false),
            state: Some(&state),
            pace: None,
            since: Cell::new(None),
        };
        std::thread::scope(|scope| {
            let other = scope.spawn(|| {
                let w = worker(1);
                assert!(w.barrier());
                assert!(w.barrier());
                assert!(!w.barrier());
            });
            let w = worker(0);
            for (step, phase) in [0, 1, 0].into_iter().enumerate() {
                let start = Instant::now();
                while state.sense.load(Ordering::Acquire) != (phase | PersistentState::WAITING) {
                    if start.elapsed() > Duration::from_secs(5) {
                        w.abort();
                        panic!("worker did not register for phase {phase}");
                    }
                    std::thread::yield_now();
                }
                if step == 2 {
                    w.abort();
                    break;
                }
                assert!(w.barrier());
            }
            other.join().unwrap();
        });
    }

    /// `verification/check.py` gives the speeds and the parts, from the Lean
    /// model whose parts are proved to have each unit once.
    #[test]
    fn verification_parts_match_the_model() {
        let Some(path) = std::env::var_os("TRIT_VERIFY_PACE_EXPECTED") else {
            return;
        };
        let text = std::fs::read_to_string(path).unwrap();
        let numbers = |part: &str| -> Vec<usize> {
            part.split_whitespace()
                .map(|n| n.parse().unwrap())
                .collect()
        };
        let mut followed = 0;
        for line in text.lines() {
            let parts: Vec<Vec<usize>> = line.split('|').map(numbers).collect();
            let ([units, align, paced], [speeds, cuts]) = (&parts[0][..], &parts[1..]) else {
                panic!("{line}")
            };
            let speeds: Vec<f32> = speeds.iter().map(|&b| f32::from_bits(b as u32)).collect();
            let seen = Seen::planned(units.div_ceil(*align), &speeds, *paced == 1);
            followed += paced;
            // Equal parts come from a plan, or from a team that has none.
            let paces = [Some(&seen), None];
            for pace in &paces[..2 - paced] {
                for rank in 0..speeds.len() {
                    let worker = Worker {
                        rank,
                        count: speeds.len(),
                        pace: *pace,
                        ..Worker::single()
                    };
                    let part = cuts[rank]..cuts[rank + 1];
                    assert_eq!(worker.aligned_range(*units, *align), part, "{line}");
                    if *align == 1 {
                        assert_eq!(worker.range(*units), part, "{line}");
                    }
                }
            }
        }
        assert!(followed > 300, "{followed} splits that follow the speeds");
    }

    #[test]
    fn persistent_run_worker_panic_does_not_deadlock() {
        let start = Instant::now();
        let res = catch_unwind(AssertUnwindSafe(|| {
            persistent_run(|w| {
                if w.rank() == w.count() - 1 {
                    panic!("deliberate persistent worker panic");
                }
                let _ = w.barrier();
            });
        }));
        assert!(res.is_err(), "panic must propagate to caller");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "panic stalled persistent barrier: {:?}",
            start.elapsed()
        );
        // Pool remains healthy for subsequent persistent and ordinary jobs.
        let total = AtomicUsize::new(0);
        persistent_run(|w| {
            total.fetch_add(w.rank() + 1, Ordering::Relaxed);
            assert!(w.barrier());
        });
        assert!(total.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn fewer_threads_until_the_guard_drops() {
        let pool = Team::new(
            0,
            Config {
                threads: 4,
                domain: 0,
                domains: Vec::new(),
                heterogeneous: false,
                core_cpus: Vec::new(),
                pin_cpus: Vec::new(),
                pin_group: None,
            },
        );
        let used = || {
            let seen = Mutex::new(std::collections::HashSet::new());
            pool.for_each(64, &|_| {
                std::thread::sleep(Duration::from_micros(500));
                seen.lock().insert(std::thread::current().id());
            });
            let count = seen.lock().len();
            count
        };
        assert_eq!(used(), 4);
        // A worker that still spins after an earlier step takes one more.
        let few = pool.use_threads(2);
        used();
        assert_eq!(used(), 2);
        // The fallback of a call that a GPU did not run.
        let all = pool.use_threads(9);
        assert_eq!(used(), 4);
        drop(all);
        used();
        assert_eq!(used(), 2);
        drop(few);
        assert_eq!(used(), 4);
    }

    #[test]
    fn persistent_run_single_active_allows_nested_for_each() {
        let pool = Team::new(
            0,
            Config {
                threads: 2,
                domain: 0,
                domains: Vec::new(),
                heterogeneous: false,
                core_cpus: Vec::new(),
                pin_cpus: Vec::new(),
                pin_group: None,
            },
        );
        pool.set_active(1);
        let hits = AtomicUsize::new(0);
        pool.persistent_run(None, &|w| {
            assert_eq!(w.count(), 1);
            assert_eq!(w.rank(), 0);
            // Must run inline without recursively locking `pool.submit`.
            pool.for_each(8, &|_| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(hits.load(Ordering::Relaxed), 8);
    }
}
