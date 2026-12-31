//! Time the host compiler from an existing training graph through PTX source.
//! No device, module load, driver JIT or execution is involved.
//! cargo run --release -p tnsr-cuda --features cuda,parallel --example bench_compile

use anyhow::{Context, Result, ensure};
use std::time::{Duration, Instant};
use tnsr_compiler::{ExecutionPlan, ReductionMode};
use tnsr_core::{
    graph::{TensorGraph, WithGrad},
    tensor::{TensorExpr as T, layer_norm},
};
use tnsr_cuda::{PtxGraph, ptx::PtxDispatch};

fn training_graph(depth: usize, varying: bool) -> Result<TensorGraph<f32, WithGrad>> {
    let mut x = T::input("x", vec![128, 128]);
    let param = || T::parameter(vec![1.; 128], vec![128]);
    for i in 0..depth {
        let h = if varying { 128 + 16 * i } else { 512 };
        let norm = layer_norm(x.clone(), 1, param(), param(), 1e-5);
        let y = norm
            .matmul(T::parameter(vec![0.; 128 * h], vec![128, h]))
            .relu();
        x = x + y.matmul(T::parameter(vec![0.; 128 * h], vec![h, 128]));
    }
    let graph: TensorGraph<f32> = x.mean_all().into();
    let loss = *graph.toposort().last().context("missing training loss")?;
    Ok(graph.with_gradients(loss))
}

fn compile(graph: &TensorGraph<f32, WithGrad>) -> Result<(String, [Duration; 5])> {
    let start = Instant::now();
    let plan = ExecutionPlan::build_for(graph, ReductionMode::DeterministicTree, &PtxDispatch)?;
    let planned = start.elapsed();
    let mut tiles = plan.lower(graph)?;
    let lowered = start.elapsed();
    tiles.optimize_indices()?;
    let optimized = start.elapsed();
    let source = PtxGraph::from(tiles).to_ptx();
    let total = start.elapsed();
    Ok((
        source,
        [
            planned,
            lowered - planned,
            optimized - lowered,
            total - optimized,
            total,
        ],
    ))
}

fn main() -> Result<()> {
    const SAMPLES: usize = 11;
    println!("Median of {SAMPLES} compilations after one warmup, in microseconds");
    println!("graph        entries    bytes     plan    lower  indices      PTX    total");
    for (name, depth, varying) in [
        ("one-layer", 1, false),
        ("repeated-16", 16, false),
        ("varying-16", 16, true),
    ] {
        let graph = training_graph(depth, varying)?;
        let (reference, _) = compile(&graph)?;
        let mut samples = [[Duration::ZERO; 5]; SAMPLES];
        for row in &mut samples {
            let (source, timings) = compile(&graph)?;
            ensure!(source == reference, "PTX changed between runs for {name}");
            *row = timings;
        }
        print!(
            "{name:<12} {:>7} {:>8}",
            reference.matches(".visible .entry ").count(),
            reference.len()
        );
        for column in 0..samples[0].len() {
            samples.sort_unstable_by_key(|row| row[column]);
            print!(" {:>8}", samples[SAMPLES / 2][column].as_micros());
        }
        println!();
    }
    Ok(())
}
