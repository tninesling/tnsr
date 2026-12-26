//! Chunk the position dimension of a tied or untied vocabulary projection.
use crate::{
    graph::{CheckpointStats, NodeIndex, TensorGraph, TensorGraphNode as Node, WithGrad},
    tensor::{IndexTensor, TensorExpr, ValueDType},
};
use anyhow::{Context, Result, ensure};

type Tensor = TensorExpr<f32>;

/// Weighted sum of indexed cross entropies for a bias-free linear projection.
///
/// `hidden` has shape `[rows, width]`, `classifier` is `[vocab, width]`, and
/// `weights` is `[rows]`. Each rank-one target chunk supplies the next contiguous
/// rows, possibly crossing a batch boundary. Masks use weight zero and still
/// require a legal target. Divide weights by the update's **total** supervised
/// count for a mean. The classifier can also be the embedding parameter.
///
/// Each multiplication produces at most `max_chunk_rows * vocab` scores.
/// Apply [checkpoint_linear_logits] after autodiff to release each chunk before
/// the next projection. Otherwise all chunks may stay live until backward.
/// This trades projection replay and gradient accumulation work for memory.
/// The shared transpose is evaluated once. Classifier gradients are summed
/// over chunks, so rounding can differ from a single dense matmul, especially
/// in BF16. This graph uses existing operations. Peak memory also depends on
/// the executor's schedule, output-gradient size, and allocator reuse.
///
/// ```
/// use tnsr_core::{Executor, SimpleExecutor, graph::TensorGraph,
///     tensor::{IndexTensor, Parameter, TensorExpr, ValueDType}};
/// use tnsr_nn::{chunked_linear_cross_entropy, checkpoint_linear_logits};
/// let x = TensorExpr::constant(vec![1., 0., 0., 1., 1., 1.], vec![3, 2]);
/// let w = Parameter::new(vec![1., 0., 0., 1.], vec![2, 2]);
/// let targets = [IndexTensor::constant(vec![0, 1], vec![2])?,
///                IndexTensor::constant(vec![1], vec![1])?];
/// let mask = TensorExpr::constant(vec![0.5, 0.5, 0.], vec![3]);
/// let loss = chunked_linear_cross_entropy(
///     x, w.clone().into(), &targets, mask, ValueDType::F32)?;
/// let mut g = TensorGraph::new();
/// let out = g.add_expr(&loss, false);
/// let (g, _) = checkpoint_linear_logits(g.with_gradients(out))?;
/// let mut exec = SimpleExecutor::new();
/// exec.execute(&g, Default::default())?;
/// assert!((exec.get_value(out).unwrap()[0] - 0.3132617).abs() < 1e-6);
/// assert_eq!(exec.get_gradients(&g)[&w.id()].len(), 4);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn chunked_linear_cross_entropy(
    hidden: Tensor,
    classifier: Tensor,
    target_chunks: &[IndexTensor],
    weights: Tensor,
    precision: ValueDType,
) -> Result<Tensor> {
    let (&[rows, width], &[vocab, channels]) =
        (hidden.shape().as_slice(), classifier.shape().as_slice())
    else {
        anyhow::bail!("expected [rows, width] hidden states and [vocab, width] classifier")
    };
    ensure!(
        rows > 0 && vocab > 0 && width > 0 && width == channels,
        "linear loss needs nonempty matrices of equal width"
    );
    ensure!(
        weights.shape().as_slice() == [rows],
        "expected one weight per row"
    );
    for count in [rows, vocab] {
        count
            .checked_mul(width)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .context("linear loss operand size overflow")?;
    }
    let mixed = precision == ValueDType::BF16;
    let project_operand = |x: Tensor| if mixed { x.cast(precision) } else { x };
    let transpose = project_operand(classifier.transpose());
    let mut start = 0;
    let mut losses = Vec::with_capacity(target_chunks.len());
    for targets in target_chunks {
        let &[count] = targets.shape().as_slice() else {
            anyhow::bail!("each target chunk must have rank one")
        };
        ensure!(
            count > 0 && count <= rows - start,
            "empty or oversized target chunk"
        );
        ensure!(
            count
                .checked_mul(vocab)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .is_some(),
            "logits size overflow"
        );
        let x = project_operand(hidden.clone().narrow(0, start, count));
        let logits = x.matmul(transpose.clone());
        let logits = if mixed {
            logits.cast(ValueDType::F32)
        } else {
            logits
        };
        losses.push(logits.indexed_cross_entropy_indices(targets.clone()));
        start += count;
    }
    ensure!(start == rows, "target chunks do not cover all rows");
    // Only scalar losses per position are concatenated. Reducing once also
    // preserves the dense loss's summation order with unequal chunks.
    Ok((Tensor::concat(&losses, 0) * weights).reduce_sum(0))
}

/// Rematerialize matmul logits feeding indexed cross entropy directly or
/// through a promotion cast. For combined policies, see [linear_logit_activations].
/// The executor must honor the checkpoint order for the memory benefit.
/// Passing a graph with an existing checkpoint schedule returns an error.
pub fn checkpoint_linear_logits(
    graph: TensorGraph<f32, WithGrad>,
) -> Result<(TensorGraph<f32, WithGrad>, CheckpointStats)> {
    let selected = linear_logit_activations(&graph)?;
    let (graph, stats) = graph.checkpoint_activations(&selected)?;
    ensure!(
        stats.recomputed_nodes > 0,
        "no logits selected for recomputation"
    );
    Ok((graph, stats))
}

/// Select the projection and optional promotion cast of each direct linear
/// cross entropy. Combine these nodes with other activation selections before
/// calling [TensorGraph::checkpoint_activations] once on the original graph.
pub fn linear_logit_activations(graph: &TensorGraph<f32, WithGrad>) -> Result<Vec<NodeIndex>> {
    let mut selected = Vec::new();
    for node in graph.graph.node_indices() {
        if !matches!(graph[node], Node::IndexedCrossEntropy { .. })
            || graph.gradient_metadata().gradient_nodes.contains(&node)
        {
            continue;
        }
        let logits = *graph.inputs(node).first().context("missing logits input")?;
        let projection = if matches!(graph[logits], Node::Cast { .. }) {
            *graph
                .inputs(logits)
                .first()
                .context("missing projection input")?
        } else {
            logits
        };
        if matches!(graph[projection], Node::MatMul { .. }) {
            selected.push(projection);
            if projection != logits {
                selected.push(logits);
            }
        }
    }
    ensure!(!selected.is_empty(), "no direct linear logits found");
    Ok(selected)
}

#[cfg(test)]
mod tests;
