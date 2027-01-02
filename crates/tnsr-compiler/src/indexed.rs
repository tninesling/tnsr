//! Closed indexed pointwise regions in differentiated graphs.
//!
//! Walk backwards from a storage boundary. Preserve all escaping values
//! as explicit arguments, and keep each nontrivial rounding in the program.
use crate::{
    graph::{NodeIndex, TensorGraph, TensorGraphNode as N},
    tensor::{UnaryOp, ValueDType},
    tile::{
        DType, RegionInput, RegionValue, VirtualTensor,
        indexed_fusion::{Op, Program},
    },
};
use petgraph::Direction;
use std::collections::{HashMap, HashSet};

#[derive(Debug)]
pub struct Region {
    pub members: Vec<NodeIndex>,
    pub inputs: Vec<NodeIndex>,
    pub program: Program,
    pub dtype: DType,
}

fn supported(n: &N<f32>) -> bool {
    matches!(
        n,
        N::Cast { .. }
            | N::Reshape { .. }
            | N::Flatten { .. }
            | N::Permute { .. }
            | N::Transpose { .. }
            | N::Narrow { .. }
            | N::BroadcastAxis { .. }
            | N::Concat { .. }
            | N::Binary { .. }
            | N::Unary {
                op: UnaryOp::Neg,
                ..
            }
    )
}

fn storage(dtypes: &HashMap<NodeIndex, ValueDType>, n: NodeIndex) -> DType {
    if dtypes.get(&n) == Some(&ValueDType::BF16) {
        DType::BF16
    } else {
        DType::F32
    }
}

fn candidate<G>(
    g: &TensorGraph<f32, G>,
    root: NodeIndex,
    order: &HashMap<NodeIndex, usize>,
    dtypes: &HashMap<NodeIndex, ValueDType>,
    claimed: &HashSet<NodeIndex>,
) -> Option<Region> {
    let mut stack = vec![root];
    let mut reachable = HashSet::new();
    // Bound exploration and generated code on large residual graphs.
    while let Some(n) = stack.pop() {
        if claimed.contains(&n) || !supported(&g[n]) || !reachable.insert(n) {
            continue;
        }
        if reachable.len() > 128 {
            return None;
        }
        stack.extend(g.inputs(n));
    }
    if !reachable
        .iter()
        .any(|&n| matches!(g[n], N::Narrow { .. } | N::Concat { .. }))
    {
        return None;
    }
    let mut members: Vec<_> = reachable.into_iter().collect();
    members.sort_unstable_by_key(|n| std::cmp::Reverse(order[n]));
    let mut inside = HashSet::new();
    members.retain(|&n| {
        let keep = n == root
            || g.graph
                .neighbors_directed(n, Direction::Outgoing)
                .all(|c| inside.contains(&c));
        if keep {
            inside.insert(n);
        }
        keep
    });
    members.reverse();
    // Avoid displacing a cheap alias or an already fused arithmetic chain.
    if !members
        .iter()
        .any(|&n| matches!(g[n], N::Concat { .. } | N::Narrow { .. }))
        || !members
            .iter()
            .any(|&n| matches!(g[n], N::Binary { .. } | N::Unary { .. }))
    {
        return None;
    }
    let mut inputs = Vec::new();
    let mut ops = Vec::new();
    let mut ids = HashMap::new();
    for &n in &members {
        let mut args = Vec::new();
        let shape = g[n].shape();
        if shape.contains(&0)
            || shape.len() > 8
            || shape.iter().try_fold(1_usize, |a, b| a.checked_mul(*b))? > u32::MAX as usize
        {
            return None;
        }
        for i in g.inputs(n) {
            let id = *ids.entry(i).or_insert_with(|| {
                let shape = g[i].shape().clone();
                let arg = RegionInput {
                    node: i,
                    value: RegionValue(inputs.len()),
                    tensor: VirtualTensor::identity(i, shape.clone(), storage(dtypes, i)),
                    source_shape: shape,
                };
                inputs.push(i);
                ops.push(Op::Input(arg));
                ops.len() - 1
            });
            args.push(id);
        }
        let first = *args.first()?;
        let op = match &g[n] {
            N::Cast { dtype, .. } => {
                if *dtype == ValueDType::F32
                    || n == root
                    || storage(dtypes, g.inputs(n)[0]) == DType::BF16
                {
                    ids.insert(n, first);
                    continue;
                }
                Op::RoundBF16(first)
            }
            N::Reshape { .. } | N::Flatten { .. } => Op::Reshape(first, shape.clone()),
            N::Permute { axes, .. } => Op::Permute(first, axes.clone()),
            N::Transpose { .. } => {
                let mut axes: Vec<_> = (0..shape.len()).collect();
                axes.swap(shape.len().checked_sub(2)?, shape.len() - 1);
                Op::Permute(first, axes)
            }
            N::Narrow { axis, start, .. } => Op::Narrow {
                input: first,
                axis: *axis,
                start: *start,
                len: shape[*axis],
            },
            N::BroadcastAxis { axis, .. } => Op::Broadcast {
                input: first,
                axis: *axis,
                len: shape[*axis],
            },
            N::Concat { axis, .. } => Op::Concat {
                inputs: args,
                axis: *axis,
            },
            N::Binary { op, .. } => Op::Binary(*op, first, *args.get(1)?),
            N::Unary {
                op: UnaryOp::Neg, ..
            } => Op::Neg(first),
            _ => return None,
        };
        ops.push(op);
        if n != root
            && storage(dtypes, n) == DType::BF16
            && matches!(g[n], N::Binary { .. } | N::Unary { .. })
        {
            ops.push(Op::RoundBF16(ops.len() - 1));
        }
        ids.insert(n, ops.len() - 1);
    }
    if inputs.len() > 16 {
        return None;
    }
    let program = Program {
        ops,
        output: ids[&root],
    };
    if program.output_shape().ok()? != *g[root].shape() {
        return None;
    }
    Some(Region {
        members,
        inputs,
        program,
        dtype: storage(dtypes, root),
    })
}

/// Keep regions disjoint from both one another and existing scheduled kernels.
pub fn plan<G>(
    g: &TensorGraph<f32, G>,
    topo: &[NodeIndex],
    dtypes: &HashMap<NodeIndex, ValueDType>,
    reserved: &HashSet<NodeIndex>,
) -> HashMap<NodeIndex, Region> {
    let order = topo.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    let mut claimed = reserved.clone();
    let mut regions = HashMap::new();
    for &n in topo.iter().rev() {
        if claimed.contains(&n)
            || !(matches!(
                g[n],
                N::Cast {
                    dtype: ValueDType::BF16,
                    ..
                } | N::Concat { .. }
            ) || matches!(g[n], N::Binary { .. }) && storage(dtypes, n) == DType::BF16)
        {
            continue;
        }
        if let Some(region) = candidate(g, n, &order, dtypes, &claimed) {
            claimed.extend(region.members.iter().copied());
            regions.insert(n, region);
        }
    }
    regions
}

#[cfg(test)]
mod tests;
