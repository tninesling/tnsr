//! Neural network layers, differentiable activations and decoder sessions.
//! CUDA support is optional. The public model types share the same tensors
//! and graph representation as the CPU executor in `tnsr-core`.
mod nn;
pub use nn::*;

use tnsr_core::{Backend, Executor, SimpleExecutor, graph, parameters, tensor};
#[cfg(feature = "cuda")]
use tnsr_cuda::ptx;
#[cfg(all(test, feature = "cuda"))]
use tnsr_tile::tile;
