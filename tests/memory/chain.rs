use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, collections::HashMap};
use tnsr::{Executor, SimpleExecutor, graph::TensorGraph, tensor::TensorExpr};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

/// Vector length for chain nodes; each node buffer is `LEN * 4` bytes.
pub(super) const LEN: usize = 4096;
pub(super) const NODE_BYTES: usize = LEN * size_of::<f32>();

/// Builds `x -> neg -> ... -> neg` with `depth` negations.
pub(super) fn chain_graph(depth: usize) -> TensorGraph<f32> {
    let mut expr = TensorExpr::<f32>::input("x", vec![LEN]);
    for _ in 0..depth {
        expr = -expr;
    }
    expr.into()
}

/// Executes a negation chain, returning the executor (for stats) and the
/// bytes allocated from the OS inside the measured region.
pub(super) fn run_chain(depth: usize) -> (SimpleExecutor<f32>, usize) {
    let graph = chain_graph(depth);
    let mut executor = SimpleExecutor::new();

    let mut inputs = HashMap::new();
    inputs.insert("x".to_string(), vec![1.0f32; LEN]);

    let region = Region::new(GLOBAL);
    let output = executor.execute(&graph, inputs).unwrap();
    assert_eq!(output.len(), LEN);

    (executor, region.change().bytes_allocated)
}
