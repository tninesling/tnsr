//! Tile IR, access maps and lowering from differentiable tensor graphs.
//! The optional CUDA scheduling rules operate without a device or driver.

#[cfg(test)]
use tnsr_core::{Executor, SimpleExecutor};
use tnsr_core::{graph, tensor};

pub mod tile;
pub use tile::{MatMulPrecision, TileGraph, TileIR, TileIRBuilder};
