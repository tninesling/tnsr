//! CUDA execution for tnsr. Enable the `cuda` feature to build this backend.
//! The shared tensor graph and the tile IR have no driver dependency.
#![cfg(feature = "cuda")]

#[cfg(test)]
extern crate self as tnsr;

pub mod alloc;
pub mod ptx;
pub use ptx::{PtxExecutor, PtxGraph, PtxTarget};
use tnsr_core::{Executor, graph, tensor};
use tnsr_tile::tile;

#[cfg(test)]
use tnsr_core::{SimpleExecutor, parameters};
#[cfg(test)]
use tnsr_nn as nn;

#[cfg(test)]
mod tile_tests;
