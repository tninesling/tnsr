use super::*;

const SCOPE: Scope = Scope {
    revision: 1,
    adapter: 0,
    tokenizer_template: 0,
    attention: 0,
    precision: 0,
    isolation: 0,
};
const LIMITS: Limits = Limits {
    logical_depths: 2,
    tokens_per_page: 2,
    physical_pages: 12,
    max_context: 16,
    max_requests: 3,
    prefill_budget: 2,
    chunk_size: 2,
};

#[test]
fn active_decode_turns_do_not_starve_prompt_chunks() -> Result<()> {
    let mut s = Scheduler::new(LIMITS, 1)?;
    s.submit(1, SCOPE, &[1], 3)?;
    s.submit(2, SCOPE, &[2, 3, 4], 1)?;
    s.submit(3, SCOPE, &[7, 8], 1)?;
    assert!(s.submit(4, SCOPE, &[1], 0).is_err());
    for expected in [
        vec![(1, false, 0..1), (2, false, 0..1)],
        vec![(1, true, 1..2), (3, false, 0..2)],
        vec![(1, true, 2..3), (3, true, 2..3), (2, false, 1..3)],
        vec![(1, true, 3..4), (2, true, 3..4)],
    ] {
        let jobs = s.turn()?;
        assert_eq!(
            jobs.iter()
                .map(|j| (j.id(), j.is_decode(), j.positions()))
                .collect::<Vec<_>>(),
            expected
        );
        for job in jobs {
            s.complete(&job, false)?;
        }
    }
    assert!(s.turn()?.is_empty());
    Ok(())
}

#[test]
fn cancellation_waits_for_the_fence_and_rejects_stale_completions() -> Result<()> {
    let mut s = Scheduler::new(
        Limits {
            physical_pages: 4,
            ..LIMITS
        },
        1,
    )?;
    assert!(s.submit(0, SCOPE, &[1], 4).is_err());
    s.submit(1, SCOPE, &[1, 2], 1)?;
    assert_eq!(s.live_pages(), 0);
    assert!(s.submit(2, SCOPE, &[1], 1).is_err());
    let first = s.turn()?.pop().unwrap();
    assert_ne!(first.pages()[0], first.pages()[1]);
    s.cancel(1)?;
    assert_eq!(s.live_pages(), 2);
    s.submit(2, SCOPE, &[3, 4], 0)?;
    let second = s.turn()?.pop().unwrap();
    assert!(second.pages().iter().all(|p| !first.pages().contains(p)));
    assert!(s.submit(3, SCOPE, &[5], 0).is_err());
    s.complete(&first, false)?;
    assert_eq!(s.live_pages(), 2);
    s.submit(1, SCOPE, &[1], 0)?;
    let next = s.turn()?.pop().unwrap();
    assert!(s.complete(&first, false).is_err());
    s.complete(&next, true)?;
    s.complete(&second, false)?;
    assert_eq!(s.live_pages(), 2);
    s.submit(4, SCOPE, &[1, 2, 3, 4], 0)?;
    assert_eq!(s.live_pages(), 0);
    s.cancel(4)?;
    assert!(s.turn()?.is_empty());
    Ok(())
}

#[test]
fn completed_prefix_pages_are_shared_and_tails_are_private() -> Result<()> {
    let mut s = Scheduler::new(
        Limits {
            prefill_budget: 12,
            chunk_size: 8,
            ..LIMITS
        },
        1,
    )?;
    let prompt = [1, 2, 3, 4, 5];
    s.submit(1, SCOPE, &prompt, 0)?;
    let first = s.turn()?.pop().unwrap();
    s.complete(&first, false)?;
    assert_eq!(s.live_pages(), 4);
    assert_eq!(s.submit(2, SCOPE, &prompt, 0)?, 4);
    assert_eq!(s.submit(3, SCOPE, &[1, 2, 3, 4, 6], 0)?, 4);
    assert_eq!(s.submit(4, SCOPE, &prompt[..4], 0)?, 2);
    let jobs = s.turn()?;
    assert_eq!(jobs[0].positions(), 4..5);
    assert_eq!(&jobs[0].pages()[..4], &jobs[1].pages()[..4]);
    assert_ne!(&jobs[0].pages()[4..], &jobs[1].pages()[4..]);
    assert_eq!(jobs[2].positions(), 2..4);
    assert_eq!(s.live_pages(), 10);
    s.reload(2)?;
    for job in jobs {
        s.complete(&job, false)?;
    }
    assert_eq!(s.live_pages(), 0);
    assert!(s.submit(5, SCOPE, &prompt, 0).is_err());
    assert_eq!(
        s.submit(
            5,
            Scope {
                revision: 2,
                ..SCOPE
            },
            &prompt,
            0
        )?,
        0
    );
    Ok(())
}

#[test]
fn isolate_prefixes_by_all_execution_and_trust_settings() -> Result<()> {
    let mut s = Scheduler::new(LIMITS, 1)?;
    s.submit(0, SCOPE, &[1, 2], 0)?;
    let first = s.turn()?.pop().unwrap();
    s.complete(&first, false)?;
    for scope in [
        Scope {
            adapter: 1,
            ..SCOPE
        },
        Scope {
            tokenizer_template: 1,
            ..SCOPE
        },
        Scope {
            attention: 1,
            ..SCOPE
        },
        Scope {
            precision: 1,
            ..SCOPE
        },
        Scope {
            isolation: 1,
            ..SCOPE
        },
    ] {
        assert_eq!(s.submit(1, scope, &[1, 2, 3], 0)?, 0);
        s.cancel(1)?;
    }
    assert_eq!(s.submit(2, SCOPE, &[1, 9, 3], 0)?, 0);
    assert_eq!(s.submit(3, SCOPE, &[1, 2, 3], 0)?, 2);
    Ok(())
}

#[test]
fn repeated_partial_prompts_have_one_entry_and_old_decodes_drain() -> Result<()> {
    let mut s = Scheduler::new(
        Limits {
            prefill_budget: 4,
            chunk_size: 4,
            ..LIMITS
        },
        1,
    )?;
    for token in 1..=24 {
        let reuse = s.submit(1, SCOPE, &[1, 2, token], 1)?;
        assert_eq!(reuse, if token == 1 { 0 } else { 2 });
        let job = s.turn()?.pop().unwrap();
        s.complete(&job, token < 24)?;
        assert_eq!(s.prefixes.len(), 1);
    }
    s.reload(2)?;
    s.submit(
        2,
        Scope {
            revision: 2,
            ..SCOPE
        },
        &[1, 2, 3],
        0,
    )?;
    let jobs = s.turn()?;
    assert!(jobs[0].is_decode());
    assert_eq!(jobs[0].scope().revision, 1);
    assert_eq!(jobs[1].scope().revision, 2);
    assert_eq!(jobs[1].positions(), 0..3);
    for job in jobs {
        s.complete(&job, false)?;
    }
    assert_eq!(s.live_pages(), 2);
    Ok(())
}
