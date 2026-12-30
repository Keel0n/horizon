//! The output threads that still have a pad. Dropping a link only tells its thread to stop and
//! leaves it to end by itself: a write the system holds up must not hold up the game.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The threads of one kind of output, each with the pad it writes to and its stop flag.
pub(crate) struct Workers<T: 'static> {
    running: Mutex<Vec<(T, Arc<AtomicBool>)>>,
    /// A thread ended, or was told to.
    changed: Condvar,
    /// Whether two of them may write to the same pad.
    same_pad: fn(T, T) -> bool,
}

impl<T: Copy> Workers<T> {
    pub(crate) const fn new(same_pad: fn(T, T) -> bool) -> Self {
        Workers {
            running: Mutex::new(Vec::new()),
            changed: Condvar::new(),
            same_pad,
        }
    }

    fn running(&self) -> MutexGuard<'_, Vec<(T, Arc<AtomicBool>)>> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// List a thread about to start. It keeps the [`Worker`] until it is done with the pad.
    pub(crate) fn add(&'static self, pad: T) -> Worker<T> {
        let stop = Arc::new(AtomicBool::new(false));
        self.running().push((pad, stop.clone()));
        Worker {
            workers: self,
            pad,
            stop,
        }
    }

    /// Tell the thread of `stop` to stop.
    pub(crate) fn stop(&self, stop: &AtomicBool) {
        // Under the lock, so a thread about to wait can't miss it.
        let running = self.running();
        stop.store(true, Ordering::Relaxed);
        drop(running);
        self.changed.notify_all();
    }

    /// Whether the thread of `stop` has to wait before it writes to `pad`: another one was told
    /// to stop and still has it. What that one's stuck write sends would land on top of the new
    /// one's. A thread told to stop waits for nobody.
    pub(crate) fn must_wait(&self, pad: T, stop: &Arc<AtomicBool>) -> bool {
        self.held(&self.running(), pad, stop)
    }

    /// A non-worker output must not race the old writer's final zero.
    #[cfg(any(windows, test))]
    pub(crate) fn stopping(&self, pad: T) -> bool {
        self.running()
            .iter()
            .any(|(other, stopped)| stopped.load(Ordering::Relaxed) && (self.same_pad)(*other, pad))
    }

    fn held(&self, running: &[(T, Arc<AtomicBool>)], pad: T, stop: &Arc<AtomicBool>) -> bool {
        !stop.load(Ordering::Relaxed)
            && running.iter().any(|(other, stopped)| {
                stopped.load(Ordering::Relaxed)
                    && !Arc::ptr_eq(stopped, stop)
                    && (self.same_pad)(*other, pad)
            })
    }

    /// Wait until [`Workers::must_wait`] says no.
    pub(crate) fn wait_turn(&self, pad: T, stop: &Arc<AtomicBool>) {
        drop(
            self.changed
                .wait_while(self.running(), |running| self.held(running, pad, stop))
                .unwrap_or_else(PoisonError::into_inner),
        );
    }

    /// Wait for the threads told to stop, until `end` at most.
    pub(crate) fn finish(&self, end: Instant) {
        let limit = end.saturating_duration_since(Instant::now());
        let _ = self
            .changed
            .wait_timeout_while(self.running(), limit, |running| {
                running.iter().any(|(_, stop)| stop.load(Ordering::Relaxed))
            });
    }
}

/// A listed thread; dropping this takes it off the list.
pub(crate) struct Worker<T: 'static + Copy> {
    workers: &'static Workers<T>,
    pad: T,
    pub(crate) stop: Arc<AtomicBool>,
}

impl<T: Copy> Worker<T> {
    pub(crate) fn wait_turn(&self) {
        self.workers.wait_turn(self.pad, &self.stop);
    }
}

impl<T: Copy> Drop for Worker<T> {
    fn drop(&mut self) {
        self.workers
            .running()
            .retain(|(_, stop)| !Arc::ptr_eq(stop, &self.stop));
        self.workers.changed.notify_all();
    }
}

/// How long a vibration waits to be played: not until a pad that hangs answers minutes later.
pub(crate) const RUMBLE_WAIT: Duration = Duration::from_secs(2);

#[cfg(test)]
#[test]
fn handoff_waits_for_the_same_pads_final_write_only() {
    static OUTPUTS: Workers<u8> = Workers::new(|a, b| a == b);
    let writer = OUTPUTS.add(1);
    OUTPUTS.stop(&writer.stop);
    assert!(OUTPUTS.stopping(1));
    assert!(!OUTPUTS.stopping(2));
    drop(writer);
    assert!(!OUTPUTS.stopping(1));
}
