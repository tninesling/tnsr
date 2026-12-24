use super::*;

fn timed(seconds: f64) -> TrainingProgress {
    TrainingProgress {
        training_seconds: Some(seconds),
        ..Default::default()
    }
}

#[test]
fn preserves_decoder_lr_bits_including_warmup_ceil() -> Result<()> {
    let peak = 3e-4_f32;
    let s = TokenCosineSchedule::new(peak, 10001)?;
    assert_eq!(s.warmup(), 101);
    for count in 0..=10001 {
        let expected = if count <= 101 {
            peak * count as f32 / 101.
        } else {
            let t = (count - 101) as f64 / 9900.;
            peak * (0.55 + 0.45 * (std::f64::consts::PI * t).cos() as f32)
        };
        assert_eq!(s.rate(count)?.to_bits(), expected.to_bits());
    }
    assert_eq!(TokenCosineSchedule::new(peak, 1)?.rate(1)?, peak);
    assert!(s.rate(10002).is_err());
    for bad in [f32::INFINITY, f32::NAN, 0., -1.] {
        assert!(TokenCosineSchedule::new(bad, 1).is_err());
    }
    assert!(TokenCosineSchedule::new(peak, 0).is_err());
    Ok(())
}

#[test]
fn resumes_on_a_milestone_without_duplicate_checkpoint() -> Result<()> {
    let schedule = TokenCosineSchedule::new(1e-4, 1000)?;
    let policy = CheckpointPolicy {
        interval: Some(4),
        steps: &[2, 5],
        seconds: &[1, 2, 3, 10],
        stop_at_deadline: true,
    };
    let mut run = TrainingSession::new(schedule, timed(0.), 8, policy)?;
    assert!(!run.checkpoint_due());
    run.advance(7, 0.5)?;
    assert!(!run.checkpoint_due());
    // An explicit checkpoint coincides with crossing three milestones.
    run.advance(6, 2.5)?;
    assert!(run.checkpoint_due());
    let mut resumed = TrainingSession::new(schedule, run.progress(), 6, policy)?;
    assert_eq!(resumed.last_step(), 8);
    assert!(!resumed.checkpoint_due());
    for (targets, duration, save, done) in [
        (9, 0.5, false, false),
        (50, 1., true, false),
        (22, 1., true, false),
        (33, 4.5, true, true),
    ] {
        assert_eq!(
            run.next_rate(targets)?.to_bits(),
            resumed.next_rate(targets)?.to_bits()
        );
        for session in [&mut run, &mut resumed] {
            session.advance(targets, duration)?;
            assert_eq!(session.checkpoint_due(), save);
            assert_eq!(session.done(), done);
        }
        assert_eq!(run.progress(), resumed.progress());
    }
    assert!(run.next_rate(1).is_err());
    assert!(run.advance(1, 1.).is_err());
    assert!(TrainingSession::new(schedule, run.progress(), 1, policy).is_err());
    Ok(())
}

#[test]
fn snapshots_continue_past_last_milestone_and_save_final_step() -> Result<()> {
    let schedule = TokenCosineSchedule::new(1e-4, 1000)?;
    let policy = CheckpointPolicy {
        seconds: &[3],
        ..Default::default()
    };
    let mut session = TrainingSession::new(schedule, timed(0.), 3, policy)?;
    session.advance(32, 3.5)?;
    assert!(session.checkpoint_due());
    assert!(!session.done());
    let mut resumed = TrainingSession::new(schedule, session.progress(), 2, policy)?;
    resumed.advance(32, 1.)?;
    assert!(!resumed.checkpoint_due());
    resumed.advance(32, 1.)?;
    assert!(resumed.done() && resumed.checkpoint_due());
    assert_eq!(resumed.progress().training_seconds, Some(5.5));
    Ok(())
}

#[test]
fn rejects_bad_counters_and_preserves_progress_on_error() -> Result<()> {
    let s = TokenCosineSchedule::new(1e-4, u64::MAX)?;
    let policy = CheckpointPolicy {
        seconds: &[2],
        ..Default::default()
    };
    for seconds in [&[0][..], &[2, 2], &[3, 1]] {
        assert!(CheckpointPolicy { seconds, ..policy }.validate().is_err());
    }
    assert!(
        CheckpointPolicy {
            steps: &[0],
            ..policy
        }
        .validate()
        .is_err()
    );
    assert!(
        CheckpointPolicy {
            interval: Some(0),
            ..policy
        }
        .validate()
        .is_err()
    );
    assert!(TrainingSession::new(s, TrainingProgress::default(), 1, policy).is_err());
    assert!(TrainingSession::new(s, timed(-1.), 1, policy).is_err());
    assert!(TrainingSession::new(s, timed(1.), 1, CheckpointPolicy::default()).is_err());
    assert!(
        TrainingSession::new(
            s,
            TrainingProgress {
                step: usize::MAX,
                ..timed(1.)
            },
            1,
            policy
        )
        .is_err()
    );
    let mut run = TrainingSession::new(s, timed(0.), 2, policy)?;
    run.advance(20, 3.)?;
    let saved = run.progress();
    for (targets, time) in [(0, 1.), (1, f64::NAN), (1, -0.1), (u64::MAX, 1.)] {
        assert!(run.advance(targets, time).is_err());
        assert_eq!(run.progress(), saved);
        assert!(run.checkpoint_due());
    }
    Ok(())
}

#[test]
fn untimed_session_stops_at_exact_token_horizon() -> Result<()> {
    let mut run = TrainingSession::new(
        TokenCosineSchedule::new(1e-4, 100)?,
        TrainingProgress::default(),
        8,
        CheckpointPolicy::default(),
    )?;
    assert!(run.next_rate(101).is_err());
    assert!(run.advance(101, 0.).is_err());
    assert_eq!(run.progress(), TrainingProgress::default());
    run.advance(100, 60.)?;
    assert_eq!(run.progress().training_seconds, None);
    assert!(run.done() && run.checkpoint_due());
    Ok(())
}
