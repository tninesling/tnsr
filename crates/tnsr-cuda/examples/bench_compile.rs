//! Time the host compiler from an existing training graph through PTX source.
//! No device, module load, driver JIT or execution is involved.
//! Includes cost-aware fusion with the default analytical scorer, without
//! device-specific scheduling. Pass --greedy to skip the fusion search.
//! Pass --decoders for the 126M and 500M FP32 decoder training graphs at 512
//! tokens. Model initialization and differentiation are outside the timer.
//! cargo run --release -p tnsr-cuda --features cuda --example bench_compile

use anyhow::{Context, Result, ensure};
use std::time::{Duration, Instant};
use tnsr_compiler::{AnalyticalFusionScorer, ExecutionPlan, FusionPolicy, ReductionMode};
use tnsr_core::{
    graph::{GradientOptions, TensorGraph, WithGrad},
    tensor::{IndexTensor, TensorExpr as T, ValueDType, layer_norm},
};
use tnsr_cuda::{PtxGraph, ptx::PtxDispatch};
use tnsr_lm::{Decoder, Preset};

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

fn decoder_graph(preset: Preset) -> Result<TensorGraph<f32, WithGrad>> {
    let model = Decoder::new(preset.config(), 42)?;
    let input = |name| IndexTensor::input(name, vec![1, 512]);
    let loss = model.loss(input("tokens"), input("targets"), ValueDType::F32)?;
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&loss, false);
    Ok(graph.with_gradients_with_options(
        output,
        GradientOptions {
            compact_softmax: true,
        },
    ))
}

fn compile(
    graph: &TensorGraph<f32, WithGrad>,
    policy: FusionPolicy,
) -> Result<(String, [Duration; 6])> {
    let start = Instant::now();
    let mut plan = ExecutionPlan::build_for(graph, ReductionMode::DeterministicTree, &PtxDispatch)?;
    let planned = start.elapsed();
    if policy == FusionPolicy::CostAware {
        plan.select_fusion(graph, &AnalyticalFusionScorer::default())?;
    }
    let fused = start.elapsed();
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
            fused - planned,
            lowered - fused,
            optimized - lowered,
            total - optimized,
            total,
        ],
    ))
}

const SAMPLES: usize = 11;

fn benchmark(name: &str, graph: &TensorGraph<f32, WithGrad>, policy: FusionPolicy) -> Result<()> {
    let (reference, _) = compile(graph, policy)?;
    let mut samples = [[Duration::ZERO; 6]; SAMPLES];
    for row in &mut samples {
        let (source, timings) = compile(graph, policy)?;
        ensure!(source == reference, "PTX changed between runs for {name}");
        *row = timings;
    }
    print!(
        "{name:<12} {:>6} {:>7} {:>8}",
        graph.graph.node_count(),
        reference.matches(".visible .entry ").count(),
        reference.len()
    );
    for column in 0..samples[0].len() {
        samples.sort_unstable_by_key(|row| row[column]);
        print!(" {:>8}", samples[SAMPLES / 2][column].as_micros());
    }
    println!();
    Ok(())
}

fn main() -> Result<()> {
    let mut policy = FusionPolicy::CostAware;
    let mut decoders = false;
    for option in std::env::args().skip(1) {
        match option.as_str() {
            "--greedy" => policy = FusionPolicy::Greedy,
            "--decoders" => decoders = true,
            _ => anyhow::bail!("unknown option {option}, expected --greedy or --decoders"),
        }
    }
    println!(
        "{policy:?} fusion. Median of {SAMPLES} compilations after one warmup, in microseconds"
    );
    println!(
        "graph         nodes entries    bytes     plan   fusion    lower  indices      PTX    total"
    );
    if decoders {
        for (name, preset) in [
            ("decoder-126m", Preset::M126),
            ("decoder-500m", Preset::M500),
        ] {
            benchmark(name, &decoder_graph(preset)?, policy)?;
        }
    } else {
        for (name, depth, varying) in [
            ("one-layer", 1, false),
            ("repeated-16", 16, false),
            ("varying-16", 16, true),
        ] {
            benchmark(name, &training_graph(depth, varying)?, policy)?;
        }
    }
    Ok(())
}
