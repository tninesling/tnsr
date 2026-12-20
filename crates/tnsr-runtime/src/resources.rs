//! Common controls for pools owned by the selected executor.
use super::{Runtime, alloc::AllocStats};

impl<D> Runtime<D> {
    /// Allocation counters since construction or the last reset.
    pub fn stats(&self) -> &AllocStats {
        match self {
            Self::Cpu(e) => e.stats(),
            #[cfg(feature = "cuda")]
            Self::Ptx(e) => e.stats(),
            #[cfg(feature = "cuda")]
            Self::PtxBF16(e) => e.stats(),
            #[cfg(feature = "cuda")]
            Self::PtxF16(e) => e.stats(),
        }
    }

    /// Reset counters while preserving the cached buffers.
    pub fn reset_stats(&mut self) {
        match self {
            Self::Cpu(e) => e.reset_stats(),
            #[cfg(feature = "cuda")]
            Self::Ptx(e) => e.reset_stats(),
            #[cfg(feature = "cuda")]
            Self::PtxBF16(e) => e.reset_stats(),
            #[cfg(feature = "cuda")]
            Self::PtxF16(e) => e.reset_stats(),
        }
    }

    /// Drop unused allocations without replacing the executor.
    pub fn clear_pool(&mut self) {
        match self {
            Self::Cpu(e) => e.clear_pool(),
            #[cfg(feature = "cuda")]
            Self::Ptx(e) => e.clear_pool(),
            #[cfg(feature = "cuda")]
            Self::PtxBF16(e) => e.clear_pool(),
            #[cfg(feature = "cuda")]
            Self::PtxF16(e) => e.clear_pool(),
        }
    }

    /// Inspect CUDA capture, warmup and replay counters when a device is selected.
    #[cfg(feature = "cuda")]
    pub fn replay_metrics(&self) -> Option<&tnsr_cuda::ptx::PtxReplayMetrics> {
        match self {
            Self::Cpu(_) => None,
            Self::Ptx(e) => Some(e.replay_metrics()),
            Self::PtxBF16(e) => Some(e.replay_metrics()),
            Self::PtxF16(e) => Some(e.replay_metrics()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Backend, Executor};
    use tnsr_core::{graph::TensorGraph, tensor::TensorExpr};
    #[test]
    fn cpu_pool_and_counters_have_separate_lifetimes() -> anyhow::Result<()> {
        // Constants stay outside the pool. A chain needs two live scratch
        // buffers, so recycling the previous output alone cannot satisfy it.
        let graph: TensorGraph<f32> = TensorExpr::constant(vec![0., -1., -2.], vec![3])
            .relu()
            .exp()
            .log()
            .into();
        let mut runtime = Runtime::<f32>::with_backend(Backend::Cpu)?;
        let run = |r: &mut Runtime<f32>| r.execute(&graph, std::collections::HashMap::new());
        assert_eq!(run(&mut runtime)?, [0.; 3]);
        assert!(runtime.stats().buffers_allocated > 0);
        runtime.reset_stats();
        assert_eq!(runtime.stats().buffers_allocated, 0);
        run(&mut runtime)?;
        assert!(runtime.stats().pool_hits > 0);
        runtime.clear_pool();
        runtime.reset_stats();
        assert_eq!(run(&mut runtime)?, [0.; 3]);
        assert!(runtime.stats().pool_misses > 0);
        #[cfg(feature = "cuda")]
        assert!(runtime.replay_metrics().is_none());
        Ok(())
    }
}
