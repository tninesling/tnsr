//! A segment begins and ends on the residual stream. Physical weights can
//! repeat, so discover application boundaries in forward dataflow order.
use super::Decoder;
use anyhow::{Result, ensure};
use std::collections::{HashMap, HashSet};
use tnsr_core::{
    graph::{CheckpointStats, NodeIndex, TensorGraph, TensorGraphNode as Node, WithGrad},
    tensor::BinaryOp,
};

type Graph = TensorGraph<f32, WithGrad>;

impl Decoder {
    /// Recompute decoder internals during backward. Save the embedding,
    /// the residual after every `interval` logical blocks, and the final
    /// residual. An interval of one rematerializes each block independently.
    /// Larger segments retain fewer boundaries but need more replay workspace.
    /// A streaming backend must recognize the original and replayed forwards.
    /// Use [Self::checkpoint_streaming_blocks] to avoid recomputing attention.
    pub fn checkpoint_blocks(
        &self,
        graph: Graph,
        interval: usize,
    ) -> Result<(Graph, CheckpointStats)> {
        self.replay_blocks(graph, interval, false, Vec::new())
    }

    /// As [Self::checkpoint_blocks], but keep the region between the packed
    /// QKV and output projections intact. This retains Q, K, V and the output
    /// for backward. Streaming kernels still rematerialize the attention scores.
    pub fn checkpoint_streaming_blocks(
        &self,
        graph: Graph,
        interval: usize,
    ) -> Result<(Graph, CheckpointStats)> {
        self.replay_blocks(graph, interval, true, Vec::new())
    }

    pub(crate) fn replay_blocks(
        &self,
        graph: Graph,
        interval: usize,
        streaming: bool,
        mut selected: Vec<NodeIndex>,
    ) -> Result<(Graph, CheckpointStats)> {
        let order = self.config().layer_order()?;
        ensure!(
            (1..=order.len()).contains(&interval),
            "checkpoint interval must be between 1 and {} logical blocks",
            order.len()
        );
        let mut residuals = Vec::new();
        let mut activations = HashSet::new();
        let mut projections = HashMap::new();
        let mut in_attention = false;
        let input_projection = if self.config().attention.mla_rank.is_some() {
            "mla_down"
        } else {
            "qkv"
        };
        let params: HashMap<_, _> = self
            .parameters()
            .iter()
            .map(|(name, p)| (p.parameter.id(), name))
            .collect();

        // Follow only descendants of the embedding. Shared mask, RoPE tables
        // and parameter views are outside the segment and are never copied.
        for n in graph.toposort() {
            if graph.gradient_metadata().gradient_nodes.contains(&n) {
                continue;
            }
            let inputs = graph.inputs(n);
            if matches!(graph[n], Node::Embedding { .. }) {
                ensure!(residuals.is_empty(), "expected one decoder embedding");
                residuals.push(n);
                activations.insert(n);
                continue;
            }
            if !inputs.iter().any(|i| activations.contains(i)) {
                continue;
            }
            activations.insert(n);
            let depth = (residuals.len() - 1) / 2;
            let layer = order[depth];
            match graph[n] {
                Node::MatMul { .. } => {
                    if let [_, weight] = inputs.as_slice()
                        && let Some(name) =
                            parameter_id(&graph, *weight).and_then(|id| params.get(&id))
                    {
                        if name.ends_with(".qkv.weight") || name.ends_with(".mla_down.weight") {
                            ensure!(
                                !in_attention
                                    && **name == format!("layer.{layer}.{input_projection}.weight"),
                                "unexpected packed projection at depth {depth}"
                            );
                            in_attention = true;
                        } else if name.ends_with(".out.weight") {
                            ensure!(in_attention, "missing packed projection at depth {depth}");
                            in_attention = false;
                        }
                        projections.insert(n, *name);
                    }
                }
                Node::Reshape { .. } | Node::Cast { .. } => {
                    if let [src] = inputs.as_slice()
                        && let Some(&name) = projections.get(src)
                    {
                        projections.insert(n, name);
                    }
                }
                Node::Binary {
                    op: BinaryOp::Add, ..
                } if inputs.first() == residuals.last() => {
                    let feed_forward = residuals.len().is_multiple_of(2);
                    let part = if feed_forward { "down" } else { "out" };
                    let expected = format!("layer.{layer}.{part}.weight");
                    ensure!(
                        !in_attention
                            && inputs.get(1).and_then(|i| projections.get(i)).copied()
                                == Some(expected.as_str()),
                        "expected {part} residual at logical depth {depth}"
                    );
                    residuals.push(n);
                    if feed_forward {
                        if depth + 1 == order.len() {
                            break;
                        }
                        if (depth + 1).is_multiple_of(interval) {
                            continue;
                        }
                    }
                }
                _ => {}
            }
            if !streaming || !in_attention {
                selected.push(n);
            }
        }
        ensure!(
            residuals.len() == 1 + 2 * order.len(),
            "incomplete decoder residual chain"
        );
        let (graph, stats) = graph.checkpoint_activations(&selected)?;
        ensure!(
            stats.recomputed_nodes > 0,
            "no decoder block activations to replay"
        );
        Ok((graph, stats))
    }
}

fn parameter_id(graph: &Graph, mut node: NodeIndex) -> Option<usize> {
    loop {
        match graph[node] {
            Node::Parameter { id, .. } => return Some(id),
            Node::Transpose { .. }
            | Node::Cast { .. }
            | Node::FakeFp8 { .. }
            | Node::FakeQuantize { .. } => node = *graph.inputs(node).first()?,
            _ => return None,
        }
    }
}
