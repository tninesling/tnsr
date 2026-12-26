//! Activation checkpointing policies for differentiated decoder graphs.
//! These leave inference and serialized model weights unchanged.
mod blocks;
use super::Decoder;
use anyhow::{Result, ensure};
use std::collections::HashSet;
use tnsr_core::graph::{
    CheckpointStats, NodeIndex, TensorGraph, TensorGraphNode as Node, WithGrad,
};

impl Decoder {
    /// Select activations by dependency on up/gate weights, not by tensor
    /// dimensions. Width collisions are common in small decoder configurations.
    /// End the region at the input to the down projection.
    pub fn checkpoint_ffn(
        &self,
        graph: TensorGraph<f32, WithGrad>,
    ) -> Result<(TensorGraph<f32, WithGrad>, CheckpointStats)> {
        self.replay_ffn(graph, Vec::new())
    }

    pub(crate) fn replay_ffn(
        &self,
        graph: TensorGraph<f32, WithGrad>,
        mut selected: Vec<NodeIndex>,
    ) -> Result<(TensorGraph<f32, WithGrad>, CheckpointStats)> {
        let projections: HashSet<_> = self
            .parameters()
            .iter()
            .filter(|(name, _)| name.ends_with(".gate.weight") || name.ends_with(".up.weight"))
            .map(|(_, p)| p.parameter.id())
            .collect();
        let mut weights: HashSet<NodeIndex> = HashSet::new();
        let mut activations: HashSet<NodeIndex> = HashSet::new();
        let mut roots = 0;
        for n in graph.toposort() {
            if graph.gradient_metadata().gradient_nodes.contains(&n) {
                continue;
            }
            let inputs = graph.inputs(n);
            match &graph[n] {
                Node::Parameter { id, .. } if projections.contains(id) => {
                    weights.insert(n);
                }
                Node::Transpose { .. }
                | Node::Cast { .. }
                | Node::FakeFp8 { .. }
                | Node::FakeQuantize { .. }
                    if inputs.iter().any(|i| weights.contains(i)) =>
                {
                    weights.insert(n);
                }
                Node::MatMul { .. } => {
                    if inputs.iter().any(|i| weights.contains(i)) {
                        roots += 1;
                        activations.insert(n);
                    }
                }
                _ if inputs.iter().any(|i| activations.contains(i)) => {
                    activations.insert(n);
                }
                _ => (),
            }
        }
        ensure!(
            roots == self.config().effective_layers()? * 2,
            "expected gate and up projections at every depth, found {roots} projections"
        );
        selected.extend(activations);
        let (graph, stats) = graph.checkpoint_activations(&selected)?;
        ensure!(
            stats.recomputed_nodes > 0,
            "FFN checkpoint did not rematerialize any activations"
        );
        Ok((graph, stats))
    }
}
