//! Reduce the matched graph to a pointer-free description of its epilogue.
use crate::ptx::mixed::qkv_grad_pack::QkvGradPack;
#[cfg(test)]
use crate::ptx::mixed::qkv_grad_pack::{self, Join};
use crate::tile::TileIR;
use anyhow::Result;
#[cfg(test)]
use tnsr_cuda_kernels::attention::{HEAD_WIDTH as TILE, Transport, forward::SHARED_BYTES};
use tnsr_cuda_kernels::attention::{
    ReadLayout, Shape,
    backward::packed::{self, Packing},
};
#[cfg(test)]
const SEQUENCE: usize = 512;
#[cfg(test)]
use crate::tile::*;
#[cfg(test)]
use crate::{
    graph::{NodeIndex, TensorGraph},
    ptx::mixed::{Binding, Value},
    tensor::{TensorExpr, ValueDType},
};
#[cfg(test)]
use anyhow::{Context, ensure};
#[cfg(test)]
use std::collections::HashMap;

fn packing(region: &QkvGradPack) -> Result<Packing<'_>> {
    let [q, k, v] = region.inputs.as_slice() else {
        anyhow::bail!("packed attention requires three input windows")
    };
    Ok(Packing {
        shape: &region.shape,
        windows: [q.window, k.window, v.window],
        tree: &region.tree,
    })
}
pub(in crate::ptx::mixed::attention_training_online) fn dquery_ir(
    shape: Shape,
    layout: ReadLayout,
    region: &QkvGradPack,
) -> Result<TileIR> {
    packed::dquery_ir(shape, layout, &packing(region)?)
}
pub(in crate::ptx::mixed::attention_training_online) fn dkeyvalue_ir(
    shape: Shape,
    layout: ReadLayout,
    region: &QkvGradPack,
) -> Result<TileIR> {
    packed::dkeyvalue_ir(shape, layout, &packing(region)?)
}

#[cfg(test)]
fn fixture(shape: Shape) -> Result<(QkvGradPack, HashMap<NodeIndex, Value>)> {
    let (b, h, s, d) = (shape.batch, shape.heads, SEQUENCE, TILE);
    let w = h * d;
    let q = TensorExpr::input("q", vec![b, h, s, d])
        .cast(ValueDType::BF16)
        .permute(vec![0, 2, 1, 3])
        .reshape(vec![b, s, w]);
    let k = TensorExpr::input("k", vec![b, h, d, s])
        .cast(ValueDType::BF16)
        .transpose()
        .permute(vec![0, 2, 1, 3])
        .reshape(vec![b, s, w]);
    let v = TensorExpr::input("v", vec![b, h, s, d])
        .cast(ValueDType::BF16)
        .permute(vec![0, 2, 1, 3])
        .reshape(vec![b, s, w]);
    let z = |n| TensorExpr::constant(vec![0.], vec![]).broadcast(vec![b, s, n]);
    let q = TensorExpr::concat(&[q, z(2 * w)], 2).cast(ValueDType::BF16);
    let k = TensorExpr::concat(&[z(w), k, z(w)], 2).cast(ValueDType::BF16);
    let v = TensorExpr::concat(&[z(2 * w), v], 2).cast(ValueDType::BF16);
    let graph: TensorGraph<f32> = ((v + k) + q).into();
    let mut regions = qkv_grad_pack::recognize(&graph);
    ensure!(regions.len() == 1, "expected exactly one baseline QKV pack");
    let region = regions.remove(0);
    let values = region
        .inputs
        .iter()
        .map(|input| {
            let shape = graph[input.source].shape().clone();
            (
                input.source,
                Value {
                    binding: Binding {
                        pointer: 1,
                        len: shape.iter().product(),
                        dtype: DType::BF16,
                    },
                    view: VirtualTensor::identity(input.source, shape.clone(), DType::BF16),
                    source_shape: shape,
                    chain: vec![],
                },
            )
        })
        .collect();
    Ok((region, values))
}

#[cfg(test)]
mod gpu;
#[cfg(test)]
mod tests;
