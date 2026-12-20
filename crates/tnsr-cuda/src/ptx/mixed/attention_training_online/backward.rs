//! Adapt the packed graph epilogue to the online backward builders.
pub(super) use tnsr_cuda_kernels::attention::backward::{
    d_key_value_ir, d_key_value_ir_with_transport, d_query_ir, d_query_ir_with_transport,
};
pub(super) mod packed;
