//! Bounded checkpoint publication. Take a detached snapshot on the training
//! thread; only the resulting write closure may run in the background.
use anyhow::{Context, Result};
use std::thread::{Builder, JoinHandle};

/// Allows at most one outstanding checkpoint. Call [Self::finish] before
/// reporting success. Dropping the writer also joins any pending thread.
#[derive(Default)]
pub struct CheckpointWriter {
    pending: Option<JoinHandle<Result<()>>>,
}

impl CheckpointWriter {
    /// Wait for any prior publication before allocating the next snapshot.
    /// The outer closure executes synchronously and may borrow training state.
    /// Its return value must own an immutable snapshot of the same step.
    pub fn submit<W>(&mut self, snapshot: impl FnOnce() -> Result<W>) -> Result<()>
    where
        W: FnOnce() -> Result<()> + Send + 'static,
    {
        self.finish()?;
        let write = snapshot()?;
        self.pending = Some(
            Builder::new()
                .name("checkpoint".into())
                .spawn(write)
                .context("launch checkpoint writer")?,
        );
        Ok(())
    }

    /// Surface completed write errors at an update boundary without blocking.
    pub fn poll(&mut self) -> Result<()> {
        if self.pending.as_ref().is_some_and(JoinHandle::is_finished) {
            self.finish()?;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        if let Some(thread) = self.pending.take() {
            thread
                .join()
                .map_err(|_| anyhow::anyhow!("checkpoint writer panicked"))?
                .context("publish checkpoint")?;
        }
        Ok(())
    }
}

impl Drop for CheckpointWriter {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;

    #[test]
    fn snapshots_are_detached_and_publications_are_serial() -> Result<()> {
        let mut writer = CheckpointWriter::default();
        let (tx, rx) = channel();
        let (go, wait) = channel();
        let mut weights = vec![1, 2];
        writer.submit(|| {
            let saved = weights.clone();
            Ok(move || {
                wait.recv()?;
                tx.send(saved)?;
                Ok(())
            })
        })?;
        weights[0] = 3;
        writer.poll()?;
        go.send(())?;
        writer.submit(|| {
            assert_eq!(rx.try_recv()?, [1, 2]);
            assert_eq!(weights[0], 3);
            Ok(|| Ok(()))
        })?;
        writer.finish()
    }

    #[test]
    fn a_failed_write_prevents_the_next_snapshot() -> Result<()> {
        let mut writer = CheckpointWriter::default();
        writer.submit(|| Ok(|| anyhow::bail!("disk full")))?;
        let error = writer
            .submit(|| -> Result<fn() -> Result<()>> { panic!("must observe prior error first") })
            .unwrap_err();
        assert_eq!(error.root_cause().to_string(), "disk full");
        writer.finish()
    }
}
