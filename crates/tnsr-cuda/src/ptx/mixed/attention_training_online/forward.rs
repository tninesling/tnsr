pub(super) use tnsr_cuda_kernels::attention::forward::*;

#[cfg(test)]
#[path = "forward/register_stats/tests.rs"]
mod tests;
