//! Exact row IR, admitted only by selected-original-plan edge evidence.
//! Backward's mean-term contraction policy comes from that plan; the graph's
//! Add shape alone is insufficient to select a numerical contract.
use super::*;
use crate::tile::TileIR;
use tnsr_compiler::row::{
    Precision, RowKernel,
    RowLayout::{Column, Matrix, Row},
    RowOp,
};
const THREADS: usize = 128;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TailBoundary {
    Unresolved,
    /// Original mean-term Mul stored F32 before a separate Add kernel.
    SeparateMeanTerm,
    /// Original pointwise region could contract the mean-term Mul and Add.
    OriginalPointwiseOpportunity,
}

/// Translate the matched primitive graph. Only the storage contract and
/// rounding boundaries are specific to this pair. Saved row scalars cut
/// the backward traversal before either forward reduction.
pub(super) fn with_kernel<T>(
    pair: &LayerNormPair,
    backward: Option<(TailBoundary, DType)>,
    build: impl FnOnce(RowKernel<'_>) -> Result<T>,
) -> Result<T> {
    if let Some((tail, incoming_dtype)) = backward {
        ensure!(
            matches!(incoming_dtype, DType::F32 | DType::BF16),
            "LN incoming storage unsupported"
        );
        ensure!(
            tail != TailBoundary::Unresolved,
            "LayerNorm tail contraction audit required"
        );
    }
    ensure!(
        supported_geometry(&pair.shape),
        "unsupported LayerNorm row geometry"
    );
    let contract = boundaries::contract(pair).context("LayerNorm edge contract changed")?;
    let stats = [pair.mean, pair.variance_plus_epsilon, pair.inverse_std];
    let mut ops = Vec::with_capacity(pair.program.len());
    let mut precision = Vec::with_capacity(pair.program.len());
    for op in &pair.program {
        if backward.is_some()
            && let Some(i) = stats.iter().position(|&n| n == op.node)
        {
            ops.push(RowOp::Input {
                slot: 3 + i,
                layout: Row,
            });
            precision.push(Precision::Ordinary);
            continue;
        }
        ops.push(match (op.kind, op.inputs.as_slice()) {
            (Kind::Input(0), []) => RowOp::Input {
                slot: 0,
                layout: Matrix,
            },
            (Kind::Input(slot @ (1 | 2)), []) => RowOp::Input {
                slot,
                layout: Column,
            },
            (Kind::Input(3), []) => RowOp::Input {
                slot: 2,
                layout: Matrix,
            },
            (Kind::Constant(bits), []) => RowOp::Constant(f32::from_bits(bits)),
            (Kind::Broadcast(_) | Kind::Reshape, &[x]) => RowOp::Alias(x),
            (Kind::Unary(kind), &[x]) => RowOp::Unary(kind, x),
            (Kind::Binary(kind), &[x, y]) => RowOp::Binary(kind, x, y),
            (Kind::Reduce(kind, 2), &[x]) => RowOp::Reduce(kind, x),
            _ => anyhow::bail!("unsupported LayerNorm row operation"),
        });
        let separate = matches!(backward, Some((TailBoundary::SeparateMeanTerm, _)));
        precision.push(if contract.checkpoints.contains(&op.node) {
            Precision::Checkpoint
        } else if op.node == contract.mean_term {
            if separate {
                Precision::Checkpoint
            } else {
                Precision::Inline
            }
        } else if contract.rounded.contains(&op.node) || (op.node == pair.backward && separate) {
            Precision::Rounded
        } else {
            Precision::Ordinary
        });
    }
    let id = |node| {
        pair.program
            .iter()
            .position(|op| op.node == node)
            .context("missing LayerNorm result")
    };
    let mut inputs = vec![("z", DType::F32), ("gamma", DType::F32)];
    let (name, outputs) = if let Some((_, incoming)) = backward {
        inputs.extend([
            ("incoming", incoming),
            ("mean", DType::F32),
            ("a", DType::F32),
            ("r", DType::F32),
        ]);
        (
            "layer_norm_pair_backward",
            vec![("dz", id(pair.backward)?, Matrix)],
        )
    } else {
        inputs.push(("beta", DType::F32));
        (
            "layer_norm_pair_forward",
            vec![
                ("y", id(pair.forward)?, Matrix),
                ("normalized", id(pair.normalized)?, Matrix),
                ("mean", id(pair.mean)?, Row),
                ("a", id(pair.variance_plus_epsilon)?, Row),
                ("r", id(pair.inverse_std)?, Row),
            ],
        )
    };
    build(RowKernel {
        name,
        width: pair.shape[2],
        lanes: THREADS,
        ops: &ops,
        precision: &precision,
        inputs: &inputs,
        outputs: &outputs,
    })
}

pub(super) fn forward(pair: &LayerNormPair) -> Result<TileIR> {
    with_kernel(pair, None, |kernel| kernel.lower())
}

pub(super) fn backward(
    pair: &LayerNormPair,
    tail: TailBoundary,
    incoming_dtype: DType,
) -> Result<TileIR> {
    with_kernel(pair, Some((tail, incoming_dtype)), |kernel| kernel.lower())
}
