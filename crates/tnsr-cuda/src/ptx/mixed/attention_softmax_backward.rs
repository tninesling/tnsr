//! Closed S512 compact attention VJP with the existing BF16 storage boundaries.
//!
//! The dot uses the existing fused-producer policy: ascending four terms per
//! lane, then the deterministic 128-thread descending shared tree. PTX may
//! contract each product/accumulate to FFMA. A baseline planner that materializes
//! products first has different f32 rounding; the established full-model gates
//! still apply. No mask, zero-probability, or nonfinite shortcut is introduced.
use super::attention_softmax::{attention_scale, binary, single};
use super::*;
use crate::tensor::{BinaryOp, ReduceOp};
use crate::tile::TileIR;
#[cfg(test)]
use crate::tile::{
    Block, Dim, Expr, ScalarBinaryOp, ScalarExpr, ScalarMemory, ScalarPredicate, Stmt,
};
use petgraph::Direction;
use std::collections::HashSet;
use tnsr_compiler::row::{RowKernel, RowLayout::Matrix, RowProgram};

const COLUMNS: usize = 512;
const THREADS: usize = 128;

pub(super) struct AttentionSoftmaxBackward {
    program: RowProgram,
    /// Emit at the original last F32 node, before the skipped BF16 cast.
    pub output: NodeIndex,
    pub narrowed: NodeIndex,
    pub probability: NodeIndex,
    pub incoming: NodeIndex,
    pub shape: Vec<usize>,
    pub members: HashSet<NodeIndex>,
}
fn identity_casts<G>(
    g: &TensorGraph<f32, G>,
    mut n: NodeIndex,
    shape: &[usize],
    members: &mut HashSet<NodeIndex>,
) -> Option<NodeIndex> {
    while matches!(
        g[n],
        TensorGraphNode::Cast {
            dtype: ValueDType::F32,
            ..
        }
    ) {
        if g[n].shape() != shape {
            return None;
        }
        members.insert(n);
        n = single(g, n)?;
    }
    Some(n)
}
pub(super) fn recognize<G>(g: &TensorGraph<f32, G>) -> Vec<AttentionSoftmaxBackward> {
    recognize_for(g, false)
}

pub(super) fn recognize_for<G>(
    g: &TensorGraph<f32, G>,
    streaming: bool,
) -> Vec<AttentionSoftmaxBackward> {
    let probabilities: HashSet<_> = super::attention_softmax::recognize_for(g, streaming)
        .iter()
        .map(|r| r.output)
        .collect();
    let dtypes = value_dtypes(g);
    let mut claimed = HashSet::new();
    let mut regions = Vec::new();
    for n in g.toposort() {
        let Some(region) = recognize_one(g, streaming, &dtypes, &probabilities, n) else {
            continue;
        };
        if region.members.iter().any(|n| claimed.contains(n)) {
            continue;
        }
        claimed.extend(region.members.iter().copied());
        regions.push(region);
    }
    regions
}
fn recognize_one<G>(
    g: &TensorGraph<f32, G>,
    streaming: bool,
    dtypes: &HashMap<NodeIndex, ValueDType>,
    probabilities: &HashSet<NodeIndex>,
    narrowed: NodeIndex,
) -> Option<AttentionSoftmaxBackward> {
    if !matches!(
        g[narrowed],
        TensorGraphNode::Cast {
            dtype: ValueDType::BF16,
            ..
        }
    ) {
        return None;
    }
    let output = single(g, narrowed)?;
    let shape = g[output].shape().clone();
    if shape.len() != 4
        || shape.contains(&0)
        || shape[2] != shape[3]
        || (!streaming && shape[2] != COLUMNS)
    {
        return None;
    }
    let mut members = HashSet::from([narrowed, output]);
    let scaled = identity_casts(g, output, &shape, &mut members)?;
    let [derivative, scale] = binary(g, scaled, BinaryOp::Mul)?;
    let coefficient = attention_scale(g, scale, &shape)?;
    members.insert(scaled);
    let derivative = identity_casts(g, derivative, &shape, &mut members)?;
    let [probability, centered] = binary(g, derivative, BinaryOp::Mul)?;
    if !probabilities.contains(&probability) {
        return None;
    }
    let [incoming, broadcast] = binary(g, centered, BinaryOp::Sub)?;
    if !matches!(g[broadcast], TensorGraphNode::BroadcastAxis { axis: 3, .. }) {
        return None;
    }
    let dot = single(g, broadcast)?;
    if !matches!(
        g[dot],
        TensorGraphNode::ReduceAxis {
            axis: 3,
            op: ReduceOp::Sum,
            ..
        }
    ) {
        return None;
    }
    let product = single(g, dot)?;
    if binary(g, product, BinaryOp::Mul)? != [probability, incoming] {
        return None;
    }
    // G is the already-rounded BF16 dP, promoted without arithmetic. Any
    // intervening view/cast that could change its mapping or rounding rejects.
    if !matches!(
        g[incoming],
        TensorGraphNode::Cast {
            dtype: ValueDType::F32,
            ..
        }
    ) || g[incoming].shape() != &shape
    {
        return None;
    }
    let mut dp = single(g, incoming)?;
    while matches!(
        g[dp],
        TensorGraphNode::Cast {
            dtype: ValueDType::BF16,
            ..
        }
    ) {
        if g[dp].shape() != &shape || dtypes.get(&single(g, dp)?) != Some(&ValueDType::BF16) {
            return None;
        }
        dp = single(g, dp)?;
    }
    if !matches!(g[dp], TensorGraphNode::MatMul { .. })
        || g[dp].shape() != &shape
        || dtypes.get(&dp) != Some(&ValueDType::BF16)
    {
        return None;
    }
    members.extend([derivative, centered, broadcast, dot, product]);
    let mut reduced = shape.clone();
    reduced[3] = 1;
    for &n in &members {
        if g[n].shape() != if n == dot { &reduced } else { &shape }
            || dtypes.get(&n)
                != Some(&if n == narrowed {
                    ValueDType::BF16
                } else {
                    ValueDType::F32
                })
        {
            return None;
        }
        if n != narrowed
            && g.graph
                .neighbors_directed(n, Direction::Outgoing)
                .any(|consumer| !members.contains(&consumer))
        {
            return None;
        }
    }
    let program = RowProgram::extract(
        g,
        output,
        &[(probability, Matrix), (incoming, Matrix)],
        &[(scale, coefficient)],
    )
    .ok()?;
    Some(AttentionSoftmaxBackward {
        program,
        output,
        narrowed,
        probability,
        incoming,
        shape,
        members,
    })
}

/// Keep the product and its row sum together in the compact softmax VJP.
fn lower(program: &RowProgram) -> Result<TileIR> {
    with_kernel(program, |k| k.lower_streamed(&[DType::BF16]))
}
fn with_kernel<T>(
    program: &RowProgram,
    build: impl FnOnce(RowKernel<'_>) -> Result<T>,
) -> Result<T> {
    build(RowKernel {
        name: "attention_softmax_backward_512",
        width: COLUMNS,
        lanes: THREADS,
        ops: &program.ops,
        precision: &program.precision,
        inputs: &[("probability", DType::F32), ("incoming", DType::BF16)],
        outputs: &[("narrowed", program.output, Matrix)],
    })
}

#[cfg(test)]
pub(super) fn row_ir() -> Result<TileIR> {
    let (graph, _, _) = tests::fixture(COLUMNS, 1, 1, true);
    let region = recognize(&graph)
        .into_iter()
        .next()
        .context("expected matched compact gradient graph")?;
    lower(&region.program)
}

impl MixedExecutor {
    pub(super) fn attention_softmax_backward(
        &mut self,
        region: &AttentionSoftmaxBackward,
    ) -> Result<()> {
        let probability = self
            .values
            .get(&region.probability)
            .context("attention backward probability missing")?
            .clone();
        let incoming = self
            .values
            .get(&region.incoming)
            .context("attention backward incoming gradient missing")?
            .clone();
        for (value, dtype) in [(&probability, DType::F32), (&incoming, DType::BF16)] {
            ensure!(
                value.binding.dtype == dtype
                    && value.source_shape == region.shape
                    && value.view.shape == region.shape
                    && value.view.access == crate::tile::IndexMap::identity(4)
                    && value.view.predicate.is_none()
                    && value.view.out_of_bounds.is_none()
                    && value.chain.is_empty(),
                "attention backward requires identity operands"
            );
        }
        let (_, narrowed) = self.alloc(region.narrowed, region.shape.clone(), DType::BF16)?;
        let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
        tiles.region_kernels = vec![crate::tile::graph::TileRegionKernel {
            region_id: 0,
            ir: lower(&region.program)?,
        }];
        tiles.optimize_indices()?;
        let graph =
            PtxGraph::from(tiles).with_target(PtxTarget::from_context(self.stream.context())?);
        let name = graph
            .region_kernel_name(0)
            .context("attention backward kernel absent")?;
        let module = self
            .stream
            .context()
            .load_module(Ptx::from_src(graph.to_ptx()))?;
        self.kernels.push(Kernel {
            owner: Some(region.narrowed),
            label: format!(
                "attention softmax backward fused BF16 shape={:?}",
                region.shape
            ),
            function: module.load_function(name)?,
            config: LaunchConfig {
                grid_dim: (
                    u32::try_from(region.shape.iter().product::<usize>() / COLUMNS)?,
                    1,
                    1,
                ),
                block_dim: (THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            },
            pointers: vec![
                probability.binding.pointer,
                incoming.binding.pointer,
                narrowed.binding.pointer,
            ],
            zero_before: None,
        });
        if self.tuner.softmax {
            with_kernel(&region.program, |k| {
                self.tuner.row(
                    &self.stream,
                    &mut self.info,
                    k,
                    &[DType::BF16],
                    &[probability.binding, incoming.binding, narrowed.binding],
                    self.kernels.last_mut().context("missing softmax")?,
                    graph.to_ptx(),
                )
            })?;
        }
        self.values.insert(region.narrowed, narrowed);
        self.info.attention_softmax_backward_regions += 1;
        Ok(())
    }
}
#[cfg(test)]
mod tests;
