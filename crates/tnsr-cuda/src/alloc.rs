//! CUDA device allocation backed by the common exact-size pool.
pub use tnsr_core::alloc::*;

/// Reusable CUDA buffer store, bucketed by exact element count.
#[derive(Debug, Default)]
pub struct CudaBufferPool<D = f32> {
    inner: ExactSizePool<cudarc::driver::CudaSlice<D>>,
}

impl<D> CudaBufferPool<D>
where
    D: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits,
{
    /// Take a device buffer of exactly `len` elements.
    pub fn take(
        &mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        len: usize,
    ) -> anyhow::Result<cudarc::driver::CudaSlice<D>> {
        self.inner
            .take_or_try_with(len, len * std::mem::size_of::<D>(), || {
                if len == 0 {
                    stream.null::<D>().map_err(anyhow::Error::from)
                } else {
                    stream.alloc_zeros::<D>(len).map_err(anyhow::Error::from)
                }
            })
    }

    /// Take a previously reserved buffer without allocating during capture.
    pub(crate) fn take_cached(
        &mut self,
        len: usize,
    ) -> anyhow::Result<cudarc::driver::CudaSlice<D>> {
        self.inner
            .take_or_try_with(len, len * std::mem::size_of::<D>(), || {
                anyhow::bail!("CUDA capture workspace miss for {len} elements")
            })
    }

    /// Return a device buffer to the pool for reuse on the same stream.
    pub fn give(&mut self, buf: cudarc::driver::CudaSlice<D>) {
        self.inner.give(buf.len(), buf);
    }

    /// Cumulative reuse counters for this pool.
    pub fn stats(&self) -> PoolStats {
        self.inner.stats()
    }

    /// Reset cumulative reuse counters without discarding cached buffers.
    pub fn reset_stats(&mut self) {
        self.inner.reset_stats();
    }

    /// Discard every cached device buffer.
    pub fn clear(&mut self) {
        self.inner.clear();
    }
}
