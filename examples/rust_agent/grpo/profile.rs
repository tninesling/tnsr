//! Opt-in host wall times on the coordinator thread. A mark charges the
//! interval *since* the previous mark to its label. CUDA callers synchronize phase boundaries when profiling.
use serde_json::{Value, json};
use std::{
    cell::RefCell, collections::BTreeMap, io::Write, marker::PhantomData, rc::Rc, time::Instant,
};

struct Clock {
    start: Instant,
    last: Instant,
    seconds: BTreeMap<&'static str, f64>,
}

impl Clock {
    fn mark(&mut self, phase: &'static str, now: Instant) {
        *self.seconds.entry(phase).or_default() += now.duration_since(self.last).as_secs_f64();
        self.last = now;
    }

    fn report(mut self, step: usize, end: Instant) -> Value {
        self.mark("other", end);
        json!({
            "grpo_profile": 1,
            "step": step,
            "wall_seconds": end.duration_since(self.start).as_secs_f64(),
            "phase_seconds": self.seconds,
        })
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Clock>> = const { RefCell::new(None) };
}

/// Non-transferable guard for one request on the current thread.
#[must_use]
pub(super) struct Timing(PhantomData<Rc<()>>);

pub(super) fn start() -> Timing {
    if std::env::var("TNSR_GRPO_PROFILE").as_deref() == Ok("1") {
        let start = Instant::now();
        ACTIVE.set(Some(Clock {
            start,
            last: start,
            seconds: BTreeMap::new(),
        }));
    }
    Timing(PhantomData)
}

#[cfg(feature = "cuda")]
pub(super) fn enabled() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

pub(super) fn mark(phase: &'static str) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(clock) = active {
            clock.mark(phase, Instant::now());
        }
    });
}

impl Timing {
    pub(super) fn finish(self, step: usize) {
        if let Some(clock) = ACTIVE.take() {
            let report = clock.report(step, Instant::now());
            // Diagnostics must not invalidate a successfully published checkpoint.
            let _ = writeln!(std::io::stderr().lock(), "{report}");
        }
    }
}

impl Drop for Timing {
    fn drop(&mut self) {
        // An early error must not leak partial times into another request.
        ACTIVE.take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn repeated_epochs_sum_and_account_for_unmarked_time() {
        let start = Instant::now();
        let mut clock = Clock {
            start,
            last: start,
            seconds: BTreeMap::new(),
        };
        clock.mark("accumulate", start + Duration::from_secs(2));
        clock.mark("step", start + Duration::from_secs(3));
        clock.mark("accumulate", start + Duration::from_secs(5));
        let report = clock.report(7, start + Duration::from_secs(6));
        assert_eq!(report["step"], 7);
        assert_eq!(report["wall_seconds"], 6.0);
        assert_eq!(
            report["phase_seconds"],
            json!({"accumulate":4., "step":1., "other":1.})
        );
    }
}
