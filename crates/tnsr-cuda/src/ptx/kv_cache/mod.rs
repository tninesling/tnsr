//! Internal CUDA support for fixed-capacity incremental decoder sessions.
//! The high-level owner in tnsr-nn builds and retains each model graph.
//! Only typed graph coordinates cross this boundary. Kernel bindings, storage
//! and all device addresses stay private to this crate.
use tnsr_cuda_kernels::decoder as attention;
mod cuda;
mod prefill;
mod stages;

use crate::graph::{NodeIndex, TensorGraph};
pub use cuda::CudaDecoder;

#[derive(Clone, Copy, Default)]
pub struct DecoderOptions {
    pub bf16: bool,
    pub scalar_prefill: bool,
}

pub struct DecodeAttention {
    pub hidden: NodeIndex,
    pub query: NodeIndex,
    pub key: NodeIndex,
    pub value: NodeIndex,
    pub output: NodeIndex,
}

pub struct DecodeGraph<'a> {
    pub graph: &'a TensorGraph<f32>,
    pub logits: NodeIndex,
    pub attention: &'a [DecodeAttention],
}
