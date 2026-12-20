//! Translate the kernel's tile geometry to a driver launch.
use cudarc::driver::LaunchConfig;
use tnsr_cuda_kernels::decoder::AttentionScan;
pub(super) use tnsr_cuda_kernels::decoder::prefill::{STATISTICS_WIDTH, ir, partitions};

pub(super) fn launch(scan: &AttentionScan) -> anyhow::Result<LaunchConfig> {
    let geometry = tnsr_cuda_kernels::decoder::prefill::geometry(scan)?;
    Ok(LaunchConfig {
        grid_dim: geometry.grid,
        block_dim: geometry.block,
        shared_mem_bytes: 0,
    })
}
