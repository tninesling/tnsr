//! CPU simulation of a graph using the dynamic FP8 training plan.
use super::{Projection, plan};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use tnsr_core::{
    SimpleExecutor,
    fp8::{Fp8Config, Fp8Tensor},
    graph::TensorGraph,
    tensor::IndexInputs,
};

/// Run the planned products on CPU with per-tensor dynamic scales. The
/// ordinary CPU executor handles all other work and retains its usual loss
/// and parameter-gradient sinks. Like native execution, this requires at
/// least one eligible product. CPU calibration rejects nonfinite samples
/// immediately. Accumulation order may differ from CUDA.
pub fn execute<G>(
    cpu: &mut SimpleExecutor<f32>,
    graph: &TensorGraph<f32, G>,
    feeds: HashMap<String, Vec<f32>>,
) -> Result<Vec<f32>> {
    execute_with_indices(cpu, graph, feeds, IndexInputs::new())
}

/// Like [execute], with separate integer feeds for embedding and loss nodes.
pub fn execute_with_indices<G>(
    cpu: &mut SimpleExecutor<f32>,
    graph: &TensorGraph<f32, G>,
    feeds: HashMap<String, Vec<f32>>,
    indices: IndexInputs,
) -> Result<Vec<f32>> {
    let selected = plan(graph)?;
    ensure!(
        !selected.is_empty(),
        "no aligned native FP8 matrix products in the graph"
    );
    cpu.execute_with_matmul(graph, feeds, indices, |node, a, b, out| {
        let Some(&projection) = selected.get(&node) else {
            return Ok(false);
        };
        project(projection, a, b, out)
            .with_context(|| format!("CPU FP8 {:?} at {node:?}", projection.role))?;
        Ok(true)
    })
}

fn project(op: Projection, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    let Projection {
        m, n, k, lhs, rhs, ..
    } = op;
    ensure!(
        a.len() == m * k && b.len() == k * n && out.len() == m * n,
        "FP8 projection extent mismatch"
    );
    let input = Fp8Tensor::quantize(a, vec![m, k], Fp8Config::calibrate(lhs, a)?)?;
    let mut transposed = Vec::new();
    transposed.try_reserve_exact(b.len())?;
    for j in 0..n {
        transposed.extend(b[j..].iter().step_by(n).copied());
    }
    let weights = Fp8Tensor::quantize(&transposed, vec![n, k], Fp8Config::calibrate(rhs, b)?)?;
    out.copy_from_slice(&input.linear(&weights)?);
    Ok(())
}
