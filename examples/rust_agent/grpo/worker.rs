//! Persistent CUDA subprocess. The first request must name the CLI inputs.
//! Subsequent checkpoint paths may change as the coordinator promotes rounds.
use super::{Options, Session, profile};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{
    io::{BufRead, Write},
    path::PathBuf,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    checkpoint: PathBuf,
    groups: PathBuf,
    output: PathBuf,
}

pub(super) fn serve(mut args: Options, input: impl BufRead, mut out: impl Write) -> Result<()> {
    let mut session = None;
    for line in input.lines() {
        let line = line?;
        let timing = profile::start();
        let request: Request =
            serde_json::from_str(&line).context("invalid GRPO worker request")?;
        if session.is_none() {
            ensure!(
                request.checkpoint == args.checkpoint
                    && request.groups == args.groups
                    && request.output == args.output,
                "first worker request must match command paths"
            );
            session = Some(Session::load(&args)?);
        }
        args.checkpoint = request.checkpoint;
        args.groups = request.groups;
        args.output = request.output;
        let policy = session.as_mut().context("missing GRPO worker state")?;
        let (width, reused) = policy
            .update(&args, true)?
            .context("worker skipped update")?;
        let step = policy.parent.step;
        timing.finish(step);
        writeln!(
            out,
            "{}",
            json!({"worker":"ok","step":step,"width":width,"reused":reused})
        )?;
        out.flush()?;
    }
    Ok(())
}
