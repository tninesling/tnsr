//! Public facade for tensor expressions, execution and neural networks.
//! Use the individual workspace crates to depend on a narrower API.
pub use tnsr_runtime as runtime;
pub use tnsr_training::optimizer;

/// Host optimizers and planning, plus device execution when CUDA is enabled.
pub mod training {
    #[cfg(feature = "cuda")]
    pub use tnsr_cuda::ptx::{mixed::MixedExecutor, resident::ResidentAdam};
    pub use tnsr_training::*;
}

#[cfg(all(feature = "ptx", not(feature = "cuda")))]
pub use tnsr_ptx as ptx;

pub use runtime::{Backend, Runtime};
pub use tnsr_compiler as compiler;
#[cfg(not(feature = "cuda"))]
pub use tnsr_core::alloc;
pub use tnsr_core::{
    Executor, SimpleExecutor, SliceIter, SliceIterMut, TracingGuard, data, fp8, get_iter,
    get_iter_mut, graph, init_chrome_tracing, parameters, quantization, tensor,
};
#[cfg(feature = "cuda")]
pub use tnsr_cuda::{alloc, ptx};
pub use tnsr_nn as nn;
/// Tile IR and the original import paths for the compiler's fusion cost model.
pub mod tile {
    pub use tnsr_compiler::{
        AnalyticalFusionScorer, FusionCost, FusionFeatures, FusionScorer, fusion_cost,
    };
    pub use tnsr_tile::tile::*;
}
