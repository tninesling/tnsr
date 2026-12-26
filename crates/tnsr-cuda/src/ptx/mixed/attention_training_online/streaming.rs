//! Early lowering of closed causal attention pairs. Suppress the square
//! intermediates before ordinary allocation, including during prefix reuse.
use super::{
    backward, forward,
    leaf::{self, Shape, Transport},
    pair_recognize::{self, CompletePair},
    runtime_screen,
};
use crate::{
    graph::{NodeIndex, TensorGraph, TensorGraphNode},
    ptx::{
        linear::program::Kernel,
        mixed::{MixedExecutor, Value},
    },
    tile::{DType, TileIR},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::LaunchConfig;
use std::collections::{HashMap, HashSet};
use tnsr_cuda_kernels::attention::QkvLayout;
#[cfg(test)]
use tnsr_cuda_kernels::attention::ReadLayout;

/// Checkpointing can redirect the entire VJP to a copy of attention. The
/// original emits the same online forward, but its statistics die at the end
/// of that kernel.
struct Primal {
    inputs: [NodeIndex; 3],
    stats: NodeIndex,
    position: usize,
}

#[derive(Default)]
pub(in crate::ptx::mixed) struct Plan {
    pairs: Vec<CompletePair>,
    primals: HashMap<NodeIndex, Primal>,
    emit: HashMap<NodeIndex, usize>,
    pub(in crate::ptx::mixed) skip: HashSet<NodeIndex>,
}
impl Plan {
    pub(in crate::ptx::mixed) fn new<G>(
        g: &TensorGraph<f32, G>,
        expected: usize,
        last: &mut HashMap<NodeIndex, usize>,
    ) -> Result<Self> {
        if expected == 0 {
            return Ok(Self::default());
        }
        let pairs = pair_recognize::recognize_for(g, &HashSet::new(), true);
        ensure!(
            pairs.len() == expected,
            "streaming attention requires {expected} closed causal D64 pairs, found {}. Use compact softmax gradients and whole 64-token tiles",
            pairs.len()
        );
        let mut emit = HashMap::new();
        let mut skip = HashSet::new();
        let mut inputs = HashSet::new();
        let masks: HashSet<_> = pairs.iter().map(|p| p.mask).collect();
        for (i, p) in pairs.iter().enumerate() {
            Shape::tiled(p.shape[0], p.shape[1], p.shape[2])?;
            inputs.extend(p.inputs);
            skip.extend(p.members.iter().copied());
            emit.insert(p.outputs[0], i);
            emit.insert(p.backward_boundary, i);
            // Reuse a suppressed ID privately for row statistics.
            for node in p
                .inputs
                .into_iter()
                .chain(p.outputs)
                .chain([p.quadratic[0]])
            {
                last.entry(node)
                    .and_modify(|x| *x = (*x).max(p.backward_position))
                    .or_insert(p.backward_position);
            }
        }
        let order = g.toposort();
        let mut primals = HashMap::new();
        let mut originals = pairs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| g.checkpoint_source(p.outputs[0]).map(|n| (n, i)))
            .collect::<HashMap<_, _>>();
        if !originals.is_empty() {
            use crate::ptx::mixed::attention_training_forward::recognize;
            let positions = order
                .iter()
                .copied()
                .enumerate()
                .map(|(i, n)| (n, i))
                .collect::<HashMap<_, _>>();
            for f in recognize::recognize_for(g, true) {
                let Some(i) = originals.remove(&f.output) else {
                    continue;
                };
                let p = &pairs[i];
                let position = positions[&f.output];
                // Re-prove the forward independently. The ordinary recognizer
                // permits external readers of both probabilities. Streaming
                // never materializes either, even for an early metadata view.
                ensure!(
                    f.shape == p.shape
                        && f.window == p.window
                        && f.mask == p.mask
                        && position < p.forward_position
                        && f.members.is_disjoint(&skip)
                        && [f.probability, f.narrowed]
                            .iter()
                            .all(|&n| g.graph.neighbors(n).all(|c| f.members.contains(&c))),
                    "streaming attention requires a closed original forward matching its replay"
                );
                let original = Primal {
                    inputs: [f.query, f.key, f.value],
                    stats: f.qk,
                    position,
                };
                // Q and K become last-used at the PV emission, after their
                // ordinary QK consumer. Hold them across prefix compaction.
                for n in original.inputs {
                    last.entry(n)
                        .and_modify(|end| *end = (*end).max(position))
                        .or_insert(position);
                }
                inputs.extend(original.inputs);
                skip.extend(f.members);
                emit.insert(f.output, i);
                primals.insert(f.output, original);
            }
            ensure!(
                originals.is_empty(),
                "unrecognized original streaming attention forward"
            );
        }
        // The verified mask and scale may be shared by all layers. Suppress
        // only their dead source expressions, never a surviving graph sink.
        for node in order.into_iter().rev() {
            if inputs.contains(&node)
                || !(masks.contains(&node)
                    || matches!(
                        g[node],
                        TensorGraphNode::Constant { .. }
                            | TensorGraphNode::Mask { .. }
                            | TensorGraphNode::Gt { .. }
                            | TensorGraphNode::Reshape { .. }
                            | TensorGraphNode::BroadcastAxis { .. }
                    ))
            {
                continue;
            }
            let mut uses = g
                .graph
                .neighbors_directed(node, petgraph::Direction::Outgoing)
                .peekable();
            if uses.peek().is_some() && uses.all(|n| skip.contains(&n)) {
                skip.insert(node);
            }
        }
        Ok(Self {
            pairs,
            primals,
            emit,
            skip,
        })
    }

    /// Mirror early publication and retained inputs in lower(). All Q/K/V
    /// operands alias the original storage through their proven maps.
    pub(in crate::ptx::mixed) fn graph_peak<G>(
        &self,
        g: &TensorGraph<f32, G>,
        last: &HashMap<NodeIndex, usize>,
    ) -> Result<usize> {
        use tnsr_training::memory::{LiveTensor, scheduled_peak_bytes};
        let mut workspace = HashMap::new();
        let mut published = HashMap::new();
        let mut reserve = |shape: &[usize], stats, first, last| -> Result<()> {
            let rows = shape[..3]
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .context("streaming row count overflow")?;
            workspace.insert(
                stats,
                LiveTensor {
                    first,
                    last,
                    bytes: rows
                        .checked_mul(3 * size_of::<f32>())
                        .context("streaming workspace overflow")?,
                },
            );
            Ok(())
        };
        for (&node, primal) in &self.primals {
            reserve(
                &self.pairs[self.emit[&node]].shape,
                primal.stats,
                primal.position,
                primal.position,
            )?;
            published.insert(node, primal.position);
        }
        for p in &self.pairs {
            reserve(
                &p.shape,
                p.quadratic[0],
                p.forward_position,
                p.backward_position,
            )?;
            published.insert(p.outputs[0], p.forward_position);
            for &grad in &p.outputs[1..] {
                published.insert(grad, p.backward_position);
            }
        }
        scheduled_peak_bytes(g, |n, mut value| {
            if let Some(&private) = workspace.get(&n) {
                return private;
            }
            if let Some(&first) = published.get(&n) {
                value.first = first;
            } else if self.skip.contains(&n) {
                value.bytes = 0;
            }
            if let Some(&end) = last.get(&n) {
                value.last = value.last.max(end);
            }
            value
        })
    }

    pub(in crate::ptx::mixed) fn windows(&self) -> Vec<usize> {
        self.pairs.iter().map(|p| p.window).collect()
    }

    pub(in crate::ptx::mixed) fn emits(&self, node: NodeIndex) -> bool {
        self.emit.contains_key(&node)
    }
    pub(in crate::ptx::mixed) fn lower(
        &self,
        e: &mut MixedExecutor,
        node: NodeIndex,
    ) -> Result<()> {
        let p = &self.pairs[self.emit[&node]];
        let shape = Shape {
            window: p.window,
            ..Shape::tiled(p.shape[0], p.shape[1], p.shape[2])?
        };
        let [paired, dq, dkt, _] = p.outputs;
        let [q, k, v, incoming] = p.inputs;
        let primal = self.primals.get(&node);
        let ([q, k, v], stats_key, o) = match primal {
            Some(f) => (f.inputs, f.stats, node),
            None => ([q, k, v], p.quadratic[0], paired),
        };
        let forward = node == o;
        let read = |id| {
            e.values
                .get(&id)
                .cloned()
                .with_context(|| format!("missing streaming input {id:?}"))
        };
        let query = read(q)?;
        let key = read(k)?;
        let value = read(v)?;
        let layout = |input: &Value, transpose| {
            leaf::prove(shape, &runtime_screen::descriptor(input), transpose).with_context(|| {
                format!(
                    "unsupported streaming layout {:?} from {:?} ({} elements)",
                    input.view, input.source_shape, input.binding.len
                )
            })
        };
        let (key_layout, group_size) =
            leaf::prove_kv(shape, &runtime_screen::descriptor(&key), true)
                .context("unsupported streaming key layout")?;
        let (value_layout, value_group) =
            leaf::prove_kv(shape, &runtime_screen::descriptor(&value), false)
                .context("unsupported streaming value layout")?;
        ensure!(
            group_size == value_group,
            "inconsistent streaming K/V groups"
        );
        let inputs = QkvLayout {
            query: layout(&query, false)?,
            key: key_layout,
            value: value_layout,
            group_size,
        };
        let q = query.binding.pointer;
        let k = key.binding.pointer;
        let v = value.binding.pointer;
        if forward {
            let (_, stats) = e.alloc(stats_key, vec![shape.bh(), shape.sequence, 3], DType::F32)?;
            let (_, output) = e.alloc(o, p.output_views[0].shape.clone(), DType::BF16)?;
            let args = vec![q, k, v, output.binding.pointer, stats.binding.pointer];
            emit(
                e,
                shape,
                o,
                "forward",
                forward::ir_with_transport(shape, inputs, Transport::Scalar)?,
                args,
            )?;
            e.info.streaming_attention_workspace_bytes += stats.binding.len * 4;
            if primal.is_none() {
                e.values.insert(stats_key, stats);
            }
            e.values.insert(o, output);
        } else {
            let grad = read(incoming)?;
            let grad_layout = layout(&grad, false)?;
            let grad = grad.binding.pointer;
            let output = read(o)?.binding.pointer;
            let stats = read(stats_key)?.binding.pointer;
            let mut allocate = |i: usize| -> Result<u64> {
                let id = p.outputs[i];
                let (_, value) = e.alloc(id, p.output_views[i].shape.clone(), DType::BF16)?;
                let ptr = value.binding.pointer;
                e.values.insert(id, value);
                Ok(ptr)
            };
            let query_grad = allocate(1)?;
            let key_grad = allocate(2)?;
            let value_grad = allocate(3)?;
            emit(
                e,
                shape,
                dq,
                "dQ + delta",
                backward::d_query_ir_with_transport(shape, inputs, grad_layout, Transport::Scalar)?,
                vec![q, k, v, output, grad, stats, query_grad],
            )?;
            emit(
                e,
                shape,
                dkt,
                "dKT + dV",
                backward::d_key_value_ir_with_transport(
                    shape,
                    inputs,
                    grad_layout,
                    Transport::Scalar,
                )?,
                vec![q, k, v, grad, stats, key_grad, value_grad],
            )?;
            e.values.remove(&stats_key);
            e.info.streaming_attention_pairs += 1;
            e.info.streaming_grouped_attention_pairs += usize::from(group_size > 1);
        }
        Ok(())
    }
}
fn emit(
    e: &mut MixedExecutor,
    shape: Shape,
    owner: NodeIndex,
    role: &str,
    ir: TileIR,
    pointers: Vec<u64>,
) -> Result<()> {
    let mut ir = ir;
    if shape.window < shape.sequence {
        ir.kernel_name.push_str(&format!("_window{}", shape.window));
    }
    let function = runtime_screen::compile(e, ir)?;
    ensure!(
        runtime_screen::resources(e, &function)?,
        "streaming attention {role} failed resource check"
    );
    e.kernels.push(Kernel {
        owner: Some(owner),
        label: format!("streaming causal attention {role} {shape:?}"),
        function,
        config: LaunchConfig {
            grid_dim: (
                u32::try_from(shape.sequence / 64)?,
                u32::try_from(shape.bh())?,
                1,
            ),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        },
        pointers,
        zero_before: None,
    });
    Ok(())
}

#[cfg(test)]
mod tests;
