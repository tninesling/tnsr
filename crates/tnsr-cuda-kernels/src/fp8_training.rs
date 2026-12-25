//! Pack native FP8 training operands directly from graph storage.
//! The reduction over the physical source is valid because the supported
//! views only reorder or repeat values, preserving the absolute maximum.
use crate::fp8_conversion::pack_mapped;
use crate::tile::{
    DType, Expr, RegionInput, RegionValue, TileIR, VirtualTensor, region::input_element_index,
};
use anyhow::{Context, Result, ensure};
use tnsr_core::{fp8::Fp8Format, graph::TensorGraphNode};

/// Pack a rank-two operand in row-major order, transposing the logical
/// RHS of A @ B for the FP8 linear kernel. Bind the complete physical
/// source in `view.dtype`, one FP32 scale, and a separate buffer of
/// `ceil(logical_len / 4)` words. Launch one thread per word.
///
/// Validate the declared reshape, permutation and broadcast chain against
/// the entire map. If a program omitted the chain, accept only a provable
/// contiguous reshape or its transpose.
pub fn pack_chain(
    view: &VirtualTensor,
    source_shape: &[usize],
    chain: &[TensorGraphNode<f32>],
    transpose: bool,
    format: Fp8Format,
) -> Result<TileIR> {
    let len = crate::extent(&view.shape)?;
    let source_len = crate::extent(source_shape)?;
    ensure!(
        view.shape.len() == 2
            && source_len <= len
            && matches!(view.dtype, DType::F32 | DType::BF16)
            && view.predicate.is_none()
            && view.out_of_bounds.is_none(),
        "FP8 operand must be an unmasked matrix covering its source storage"
    );
    let mut expected = VirtualTensor::identity(view.source, source_shape.to_vec(), view.dtype);
    for op in chain {
        ensure!(
            crate::extent(op.shape())? <= len,
            "FP8 operand intermediate exceeds output"
        );
        expected = match op {
            TensorGraphNode::BroadcastAxis { axis, shape } => expected.broadcast_axis(
                *axis,
                *shape.get(*axis).context("missing FP8 broadcast axis")?,
            )?,
            TensorGraphNode::Reshape { shape } | TensorGraphNode::Flatten { shape } => {
                expected.reshape(shape.clone())?
            }
            TensorGraphNode::Permute { axes, .. } => expected.permute(axes)?,
            TensorGraphNode::Transpose { .. } => {
                let rank = expected.shape.len();
                ensure!(rank >= 2, "FP8 operand transpose requires two axes");
                let mut axes: Vec<_> = (0..rank).collect();
                axes.swap(rank - 1, rank - 2);
                expected.permute(&axes)?
            }
            _ => anyhow::bail!("unsupported FP8 operand view {}", op.name()),
        };
        ensure!(
            expected.shape == *op.shape(),
            "FP8 operand view shape mismatch"
        );
    }
    let matches = |expected: &VirtualTensor| -> Result<bool> {
        Ok(expected.shape == view.shape
            && (expected.access == view.access
                || expected.access.normalize_in_domain(&view.shape)?
                    == view.access.normalize_in_domain(&view.shape)?))
    };
    if chain.is_empty() && !matches(&expected)? {
        let contiguous = expected.reshape(view.shape.clone())?;
        expected = if matches(&contiguous)? {
            contiguous
        } else {
            expected
                .reshape(vec![view.shape[1], view.shape[0]])?
                .permute(&[1, 0])?
        };
    }
    ensure!(matches(&expected)?, "unproven FP8 operand access map");
    // Lower the reconstructed map, never arbitrary caller-provided offsets.
    let tensor = if transpose {
        expected.permute(&[1, 0])?
    } else {
        expected
    };
    let input = RegionInput {
        node: view.source,
        value: RegionValue(0),
        tensor,
        source_shape: source_shape.to_vec(),
    };
    pack_mapped(len, format, view.dtype, |index: &Expr| {
        input_element_index(&input, &input.tensor.shape, index)
    })
}

#[cfg(test)]
mod tests;
