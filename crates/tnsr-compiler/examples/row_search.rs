//! Rank schedules for a graph-extracted softmax without loading a device.
use anyhow::{Result, bail};
use tnsr_compiler::{
    DType,
    row::{RowKernel, RowLayout::Matrix, RowMode, RowProgram, RowSearch},
};
use tnsr_core::{graph::TensorGraph, tensor::TensorExpr};

fn main() -> Result<()> {
    let mut limits = RowSearch::default();
    for arg in std::env::args().skip(1) {
        if let Some(bytes) = arg.strip_prefix("--shared-bytes=") {
            limits.max_shared_bytes = bytes.parse()?;
        } else if arg == "--allow-tree-change" {
            limits.allow_tree_change = true;
        } else {
            bail!("expected --shared-bytes=N or --allow-tree-change");
        }
    }
    let width = 512;
    let shape = vec![2, width];
    let mut graph = TensorGraph::new();
    let x = graph.add_expr(&TensorExpr::input("x", shape.clone()), false);
    let input = TensorExpr::node_ref(x, shape);
    let max = input.clone().reduce_max(1).broadcast_axis(1, width);
    let exp = (input - max).exp();
    let sum = exp.clone().reduce_sum(1).broadcast_axis(1, width);
    let out = graph.add_expr(&(exp / sum), false);
    let program = RowProgram::extract(&graph, out, &[(x, Matrix)], &[])?;
    let kernel = RowKernel {
        name: "normalize",
        width,
        lanes: 128,
        ops: &program.ops,
        precision: &program.precision,
        inputs: &[("x", DType::F32)],
        outputs: &[("p", program.output, Matrix)],
    };
    // A profiling order only. Prefer fewer barriers, then less scratch.
    let ranked = kernel.discover(RowMode::Streamed(&[DType::F32]), limits, |f| {
        (f.barriers, f.shared_bytes)
    })?;
    println!("rank,lanes,items_per_lane,scratch,barriers,shared_bytes,peak_words");
    for (i, c) in ranked.iter().enumerate() {
        let f = c.features;
        println!(
            "{},{},{},{:?},{},{},{}",
            i + 1,
            f.lanes,
            f.items_per_lane,
            f.scratch,
            f.barriers,
            f.shared_bytes,
            f.registers.peak_words
        );
    }
    Ok(())
}
