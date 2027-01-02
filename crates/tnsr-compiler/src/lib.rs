//! Plan tensor graphs and price fusion alternatives without a device or driver.
//!
//! Start with [ExecutionPlan::build] for a strict graph partition. Backends
//! use [ExecutionPlan::build_for] to supply their dispatch limits and reduction
//! trees, then [ExecutionPlan::select_fusion] to compare legal partitions.
use tnsr_core::{graph, tensor};
use tnsr_tile::tile;

mod plan;
pub use plan::*;
pub mod fp8;
pub mod fusion_cost;
pub mod indexed;
mod lowering;
pub mod matmul;
mod pointwise;
pub mod registers;
pub mod row;
pub mod traffic;
pub use fusion_cost::{AnalyticalFusionScorer, FusionCost, FusionFeatures, FusionScorer};
pub use pointwise::PointwisePlan;
pub use tile::{
    DType, MatMulCapabilities, MatMulPrecision, MatMulRegion, MatMulResources, MatMulSchedule,
    ReductionSchedule,
};

/// Constraints that affect graph partitioning before kernels are scheduled.
/// A target can limit the number of matrices dispatched by one region and
/// supply a deterministic reduction tree. Strict mode always uses serial order.
pub trait PlanningTarget {
    fn max_matmul_batch(&self) -> usize;
    fn reduction_schedule(&self, extent: usize) -> ReductionSchedule;

    /// Initial matrix schedule for both fused and standalone operations.
    /// Backends can refine this for physical layouts and resource limits.
    fn matrix_schedule(&self, m: usize, n: usize, k: usize, storage: DType) -> MatMulSchedule {
        MatMulSchedule::select_for_dtype(
            m,
            n,
            k,
            storage,
            MatMulCapabilities {
                tf32: false,
                f16: false,
                bf16: false,
            },
            MatMulPrecision::StrictF32,
        )
    }
}

/// Unbounded logical batch size and no cooperative reduction instructions.
struct Portable;
impl PlanningTarget for Portable {
    fn max_matmul_batch(&self) -> usize {
        usize::MAX
    }
    fn reduction_schedule(&self, _: usize) -> ReductionSchedule {
        ReductionSchedule::Serial
    }
}
