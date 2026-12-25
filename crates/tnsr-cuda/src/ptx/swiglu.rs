//! Standalone PTX packaging for the explicit SwiGLU training experiment.
use anyhow::Result;

use crate::tile::{TileGraph, swiglu::SwiGluTraining};

pub const FORWARD_KERNEL: &str = "swiglu_forward_0";
pub const BACKWARD_KERNEL: &str = "swiglu_backward_1";

/// Generate two kernels without changing graph selection or precision policy.
pub fn module_source(training: &SwiGluTraining) -> Result<String> {
    let graph = TileGraph::from_kernels([training.lower_forward()?, training.lower_backward()?])?;
    Ok(super::PtxGraph::from(graph).to_ptx())
}
