pub mod access;
pub mod builder;
#[cfg(feature = "cuda")]
pub mod convolution;
pub mod graph;
mod index_egraph;
mod index_optimization;
pub mod ir;
mod layout;
mod matmul_copy;
mod matmul_search;
pub mod shared_layout;
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_support;
pub use shared_layout::SharedLayout;
mod column_reduction_policy;
pub mod matmul_region;
pub mod matmul_schedule;
pub use column_reduction_policy::ColumnReductionPolicy;
pub use column_reduction_policy::{ColumnReductionLimits, ColumnReductionTile};
mod batched_attention_tile_policy;
#[cfg(feature = "cuda")]
pub use batched_attention_tile_policy::AttentionTileRole;
pub use batched_attention_tile_policy::{
    BatchedAttentionBf16TilePolicy, BatchedAttentionTileCounts,
};
pub mod large_tile_policy;
#[cfg(any(feature = "cuda", test))]
mod small_grid_split_k;
#[cfg(feature = "cuda")]
pub use small_grid_split_k::SmallGridCandidate;
#[cfg(any(feature = "cuda", test))]
pub mod ordinary_bf16_block;
pub use large_tile_policy::LargeBf16TilePolicy;
mod split_k_tile_policy;
pub use split_k_tile_policy::SplitKBf16TilePolicy;
mod medium_tile_policy;
pub use medium_tile_policy::MediumBf16TilePolicy;
pub mod online_region;
pub mod reduction_region;
pub mod row_tree;
pub use online_region::{OnlineConsumer, OnlineExpr, OnlineRegion};
pub mod pointwise;
pub mod region;
pub use pointwise::F32Pointwise;
pub mod scalar;
pub use scalar::{
    LoopCarry, ScalarBinaryOp, ScalarBuilder, ScalarExpr, ScalarMemory, ScalarPredicate,
    ScalarRounding,
};

pub use access::{
    CompareOp, Extent, IndexExpr, IndexMap, IndexPredicate, IterDim, IterDomain, IterKind,
    ScalarValue, VirtualTensor,
};
#[allow(unused_imports)]
pub use builder::TileIRBuilder;
#[allow(unused_imports)]
pub use graph::TileGraph;
#[allow(unused_imports)]
pub use ir::{
    Block, Conv2dGeometry, DType, Dim, Expr, KernelParam, MatMulLayout, MatMulPlan,
    MaxPool2dGeometry, MemorySpace, ReduceOp, Stmt, TileDType, TileIR, TileLayout, TileVar,
};
pub use matmul_region::MatMulRegion;
pub use matmul_schedule::*;
pub use reduction_region::{
    ReductionInput, ReductionInputDomain, ReductionRegion, ReductionSchedule,
};
pub use region::{FusionRegion, RegionInput, RegionOp, RegionOpKind, RegionOutput, RegionValue};

pub mod normalized_schedule;

pub mod indexed_fusion;
pub mod indexed_sum;
pub use indexed_sum::{IndexedOperand, IndexedSource, IndexedSum};

mod segments;

pub mod swiglu;

mod vjp;
pub use vjp::PointwiseVjp;
