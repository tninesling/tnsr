//! Training policy at optimizer update boundaries. The caller owns weights,
//! optimizer storage, input cursors and checkpoint I/O.
//!
//! ```
//! use tnsr_training::{CheckpointPolicy, TrainingProgress, TrainingSession, TokenCosineSchedule};
//! # fn main() -> anyhow::Result<()> {
//! let schedule = TokenCosineSchedule::new(3e-4, 10_000)?;
//! let mut run = TrainingSession::new(schedule, TrainingProgress::default(), 2,
//!     CheckpointPolicy { steps: &[1], ..Default::default() })?;
//! let rate = run.next_rate(100)?;
//! // Apply the optimizer update before committing progress.
//! run.advance(100, 0.5)?;
//! assert!(run.checkpoint_due());
//! assert_eq!(run.progress().valid_tokens, 100);
//! # Ok(()) }
//! ```

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

/// Linear warmup over the first 1% of supervised targets (rounded up),
/// then cosine decay to 10% of peak. Padding never advances this schedule.
#[derive(Clone, Copy, Debug)]
pub struct TokenCosineSchedule {
    peak: f32,
    total: u64,
}

impl TokenCosineSchedule {
    pub fn new(peak: f32, total: u64) -> Result<Self> {
        ensure!(
            peak.is_finite() && peak > 0.,
            "peak rate must be finite and positive"
        );
        ensure!(total > 0, "schedule needs at least one target");
        Ok(Self { peak, total })
    }

    pub fn peak(self) -> f32 {
        self.peak
    }
    pub fn total(self) -> u64 {
        self.total
    }
    pub fn warmup(self) -> u64 {
        self.total.div_ceil(100)
    }

    /// Use the cumulative target count including the upcoming update.
    pub fn rate(self, tokens: u64) -> Result<f32> {
        ensure!(tokens <= self.total, "target count exceeds schedule");
        let warmup = self.warmup();
        // Match the original decoder's order of operations for bitwise resume.
        let rate = if tokens <= warmup {
            self.peak * tokens as f32 / warmup as f32
        } else {
            let progress = (tokens - warmup) as f64 / (self.total - warmup) as f64;
            self.peak * (0.55 + 0.45 * (std::f64::consts::PI * progress).cos() as f32)
        };
        ensure!(rate.is_finite(), "learning rate overflow");
        Ok(rate)
    }
}

/// Cumulative counters to persist with the model and optimizer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TrainingProgress {
    pub step: usize,
    pub valid_tokens: u64,
    /// Active training time. Use `Some(0.)` when starting a timed session.
    pub training_seconds: Option<f64>,
}

/// Absolute milestones. Simultaneous triggers produce one checkpoint.
#[derive(Clone, Copy, Debug, Default)]
pub struct CheckpointPolicy<'a> {
    /// Checkpoint every N updates.
    pub interval: Option<usize>,
    /// Additional absolute update numbers.
    pub steps: &'a [usize],
    /// Strictly increasing, positive cumulative training times.
    pub seconds: &'a [u32],
    /// Stop at the first update reaching the final time milestone.
    pub stop_at_deadline: bool,
}

impl CheckpointPolicy<'_> {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.interval != Some(0)
                && !self.steps.contains(&0)
                && self.seconds.iter().all(|&v| v > 0)
                && self.seconds.windows(2).all(|w| w[0] < w[1])
                && (!self.stop_at_deadline || !self.seconds.is_empty()),
            "invalid checkpoint milestones"
        );
        Ok(())
    }
}

/// Tracks one bounded training run. Saving, validating and idle time should
/// be excluded from the durations reported to [Self::advance].
#[derive(Debug)]
pub struct TrainingSession<'a> {
    schedule: TokenCosineSchedule,
    progress: TrainingProgress,
    last: usize,
    policy: CheckpointPolicy<'a>,
    checkpoint_due: bool,
}

impl<'a> TrainingSession<'a> {
    /// Resume after any previously reached milestones using the same absolute
    /// target horizon. The last update always requests a checkpoint.
    pub fn new(
        schedule: TokenCosineSchedule,
        progress: TrainingProgress,
        additional_steps: usize,
        mut policy: CheckpointPolicy<'a>,
    ) -> Result<Self> {
        policy.validate()?;
        ensure!(additional_steps > 0, "need at least one update");
        ensure!(
            progress.valid_tokens < schedule.total(),
            "schedule exhausted"
        );
        let last = progress
            .step
            .checked_add(additional_steps)
            .context("step count overflow")?;
        ensure!(
            policy.seconds.is_empty() == progress.training_seconds.is_none(),
            "cannot switch time accounting during resume"
        );
        if let Some(elapsed) = progress.training_seconds {
            ensure!(
                elapsed.is_finite() && elapsed >= 0.,
                "invalid saved duration"
            );
            let reached = policy.seconds.partition_point(|&v| f64::from(v) <= elapsed);
            policy.seconds = &policy.seconds[reached..];
        }
        ensure!(
            !policy.stop_at_deadline || !policy.seconds.is_empty(),
            "training time budget exhausted"
        );
        Ok(Self {
            schedule,
            progress,
            last,
            policy,
            checkpoint_due: false,
        })
    }

    pub fn progress(&self) -> TrainingProgress {
        self.progress
    }

    /// Absolute update limit. A time budget can end a run sooner.
    pub fn last_step(&self) -> usize {
        self.last
    }

    /// Stop at the first of the update limit, token horizon or active deadline.
    pub fn done(&self) -> bool {
        self.progress.step == self.last
            || self.progress.valid_tokens == self.schedule.total()
            || (self.policy.stop_at_deadline && self.policy.seconds.is_empty())
    }

    /// True at a save boundary until the next successful update.
    pub fn checkpoint_due(&self) -> bool {
        self.checkpoint_due
    }

    fn next_targets(&self, targets: u64) -> Result<u64> {
        ensure!(!self.done(), "training session complete");
        ensure!(targets > 0, "no supervised targets");
        let total = self
            .progress
            .valid_tokens
            .checked_add(targets)
            .context("target count overflow")?;
        ensure!(
            total <= self.schedule.total(),
            "target count exceeds schedule"
        );
        Ok(total)
    }

    /// Compute the rate without committing the update.
    pub fn next_rate(&self, targets: u64) -> Result<f32> {
        self.schedule.rate(self.next_targets(targets)?)
    }

    /// Commit one successful optimizer update. Rejected updates leave the
    /// cursor and the checkpoint decision unchanged.
    pub fn advance(&mut self, targets: u64, seconds: f64) -> Result<()> {
        let valid_tokens = self.next_targets(targets)?;
        ensure!(
            seconds.is_finite() && seconds >= 0.,
            "invalid update duration"
        );
        let step = self.progress.step + 1;
        let training_seconds = self.progress.training_seconds.map(|total| total + seconds);
        let reached = if let Some(elapsed) = training_seconds {
            ensure!(elapsed.is_finite(), "elapsed training time overflow");
            self.policy
                .seconds
                .partition_point(|&v| f64::from(v) <= elapsed)
        } else {
            0
        };
        self.policy.seconds = &self.policy.seconds[reached..];
        self.progress = TrainingProgress {
            step,
            valid_tokens,
            training_seconds,
        };
        self.checkpoint_due = self.done()
            || reached > 0
            || self.policy.steps.contains(&step)
            || self.policy.interval.is_some_and(|k| step.is_multiple_of(k));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
