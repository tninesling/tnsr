//! Ordered scalar readback on the executor stream. The readback kernel keeps
//! the same view and BF16 conversion semantics as MixedExecutor::read.
use super::*;

/// A bounded device-side queue of scalar results. Record from one executor
/// or several sharing a resident optimizer's stream. Drain before stepping to
/// inspect non-finite losses. Entries are kept in submission order.
pub struct ScalarHistory {
    stream: Arc<CudaStream>,
    gate: Arc<Mutex<()>>,
    buffer: Option<CudaSlice<f32>>,
    len: usize,
}

impl MixedExecutor {
    pub fn scalar_history(&self, capacity: usize) -> Result<ScalarHistory> {
        ensure!(
            capacity > 0 && capacity <= isize::MAX as usize / size_of::<f32>(),
            "invalid scalar history capacity"
        );
        let _guard = self
            .gate
            .lock()
            .map_err(|_| anyhow::anyhow!("mixed stream lock poisoned"))?;
        Ok(ScalarHistory {
            stream: self.stream.clone(),
            gate: self.gate.clone(),
            buffer: Some(self.stream.alloc_zeros(capacity)?),
            len: 0,
        })
    }
}

impl ScalarHistory {
    fn buffer(&self) -> Result<&CudaSlice<f32>> {
        self.buffer.as_ref().context("scalar history released")
    }

    pub(super) fn check(&self, executor: &MixedExecutor, node: NodeIndex) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&executor.stream, &self.stream) && Arc::ptr_eq(&executor.gate, &self.gate),
            "scalar history requires the same execution stream"
        );
        ensure!(self.len < self.buffer()?.len(), "scalar history full");
        let value = executor
            .values
            .get(&node)
            .context("scalar result not retained")?;
        ensure!(
            value.view.shape.iter().all(|&d| d == 1),
            "expected a scalar result"
        );
        Ok(())
    }

    /// Queue one scalar from the current successful full run. No host read or
    /// stream fence is needed between runs. Failed submissions consume no slot.
    pub fn record(&mut self, executor: &MixedExecutor, node: NodeIndex) -> Result<()> {
        ensure!(
            executor.has_run && executor.freshness.stamp().is_some(),
            "no fresh mixed result"
        );
        self.check(executor, node)?;
        let gate = self.gate.clone();
        let _guard = gate
            .lock()
            .map_err(|_| anyhow::anyhow!("mixed stream lock poisoned"))?;
        self.enqueue(executor, node)
    }

    /// Caller has checked the result and holds the common stream gate.
    pub(super) fn enqueue(&mut self, executor: &MixedExecutor, node: NodeIndex) -> Result<()> {
        let buffer = self.buffer.as_mut().context("scalar history released")?;
        executor.materialize_readback(node, |value| {
            let mut slot = buffer.slice_mut(self.len..self.len + 1);
            self.stream.memcpy_dtod(value, &mut slot)?;
            Ok(())
        })?;
        self.len += 1;
        Ok(())
    }

    /// Copy the occupied prefix to host in one transfer and reuse the allocation.
    pub fn drain(&mut self) -> Result<Vec<f32>> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        let _guard = self
            .gate
            .lock()
            .map_err(|_| anyhow::anyhow!("mixed stream lock poisoned"))?;
        let mut host = vec![0.; self.len];
        self.stream
            .memcpy_dtoh(&self.buffer()?.slice(..self.len), &mut host)?;
        self.stream.synchronize()?;
        self.len = 0;
        Ok(host)
    }
}

impl Drop for ScalarHistory {
    fn drop(&mut self) {
        // Never free a queue inside another owner's graph capture.
        let _guard = self.gate.lock().unwrap_or_else(|err| err.into_inner());
        if self.len != 0 {
            let _ = self.stream.synchronize();
        }
        drop(self.buffer.take());
    }
}
