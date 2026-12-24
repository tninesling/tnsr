//! Explicit rematerialization of pure forward activations for backward.
//!
//! The normal graph has a single topological pass. Redirect backward users
//! to one copy of each needed operation and schedule that copy immediately
//! before its earliest derivative consumer. Ordinary liveness can then return
//! the original activation to the pool at its final forward use.
use super::{NodeIndex, TensorGraph, WithGrad};
use crate::tensor::DType;
use anyhow::{Result, ensure};
use petgraph::{Direction, visit::EdgeRef};
use std::collections::HashSet;

/// Structural counts for an activation checkpoint transformation.
/// Actual savings depend on shapes, fan-out, backend scheduling and fusion.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CheckpointStats {
    /// Operations duplicated for backward (each at most once).
    pub recomputed_nodes: usize,
    /// Derivative input slots switched from a primal to its recomputation.
    pub redirected_edges: usize,
}

impl<D, G> TensorGraph<D, G> {
    /// Original forward node for a rematerialized copy. Backends can use
    /// this hint to match fusion boundaries across passes. Revalidate the
    /// pattern before lowering since callers can edit graph storage.
    pub fn checkpoint_source(&self, copy: NodeIndex) -> Option<NodeIndex> {
        let sources = self.checkpoint_sources.as_ref()?;
        let offset = copy.index().checked_sub(sources.first()?.0.index())?;
        let &(expected, source) = sources.get(offset)?;
        (copy == expected && self.graph.node_weight(source).is_some()).then_some(source)
    }

    fn checkpoint_baseline_order(&self) -> Vec<NodeIndex> {
        // The generic DFS order can eagerly start independent derivative
        // branches (for example, a reciprocal of each saved activation).
        // Prefer construction order, which follows reverse-mode VJP creation.
        // Respect dependencies introduced by subsequent rewrites and preserve
        // the original last sink, the executor's return value.
        let last = self.toposort().last().copied();
        let mut pending: Vec<_> = self
            .graph
            .node_indices()
            .map(|n| {
                self.graph
                    .neighbors_directed(n, Direction::Incoming)
                    .count()
            })
            .collect();
        let mut ready = std::collections::BinaryHeap::new();
        let priority = |n| std::cmp::Reverse((Some(n) == last, n));
        for n in self.graph.node_indices() {
            if pending[n.index()] == 0 {
                ready.push(priority(n));
            }
        }
        let mut original = Vec::with_capacity(self.len());
        while let Some(std::cmp::Reverse((_, n))) = ready.pop() {
            original.push(n);
            for user in self.graph.neighbors(n) {
                pending[user.index()] -= 1;
                if pending[user.index()] == 0 {
                    ready.push(priority(user));
                }
            }
        }
        original
    }

    /// Graph storage is public and mutable. Never use a stale schedule after
    /// edits. Check dependencies as well as length, including parallel edges.
    pub(super) fn checkpoint_schedule(&self) -> Option<&[NodeIndex]> {
        let order = self.checkpoint_order.as_deref()?;
        if order.len() != self.len() {
            return None;
        }
        let mut positions = vec![0; self.len()];
        for (i, node) in order.iter().enumerate() {
            positions[node.index()] = i;
        }
        self.graph
            .edge_references()
            .all(|e| positions[e.source().index()] < positions[e.target().index()])
            .then_some(order)
    }
}

impl<D: DType> TensorGraph<D, WithGrad> {
    /// Schedule the graph in the same reverse-mode order as activation
    /// checkpointing, retaining every forward activation. Use as a control
    /// when measuring recomputation on backends with order-sensitive fusion.
    pub fn checkpoint_reference(mut self) -> Result<Self> {
        ensure!(
            self.checkpoint_order.is_none(),
            "graph is already checkpointed"
        );
        self.checkpoint_order = Some(self.checkpoint_baseline_order().into());
        Ok(self)
    }

    /// Keep every `interval`th operation along the longest forward dependency
    /// chain. Recompute intermediate activations needed by the backward pass.
    ///
    /// One preserves ordinary execution. This coarse policy suits chains.
    /// For graphs with wide branches or paired kernel fusions, choose explicit
    /// regions with [Self::checkpoint_activations] instead.
    pub fn checkpoint_every(self, interval: usize) -> Result<(Self, CheckpointStats)> {
        ensure!(interval > 0, "checkpoint interval must be positive");
        let mut depth = vec![0usize; self.len()];
        let mut selected = Vec::new();
        for node in self.toposort() {
            if self.gradients.gradient_nodes.contains(&node) {
                continue;
            }
            if let Some(parent) = self
                .graph
                .neighbors_directed(node, Direction::Incoming)
                .map(|n| depth[n.index()])
                .max()
            {
                depth[node.index()] = parent + 1;
                if !(parent + 1).is_multiple_of(interval) {
                    selected.push(node);
                }
            }
        }
        self.checkpoint_activations(&selected)
    }

    /// Discard selected forward values after their final forward use and
    /// recompute them just in time for differentiation. Unselected producers,
    /// sources and forward sinks are boundaries. An operation outside the
    /// backward dependency closure costs no extra work. Input order, shapes,
    /// explicit casts, forward IDs and parameter-gradient IDs are preserved.
    ///
    /// Apply once to a differentiated DAG after structural graph rewrites.
    /// The graph still consists of ordinary tensor operations, so execution
    /// backends need no special recompute kernels. A backend that reschedules
    /// may forfeit memory savings. A selection crossing a fused region may
    /// prevent its recognition.
    pub fn checkpoint_activations(
        mut self,
        recompute: &[NodeIndex],
    ) -> Result<(Self, CheckpointStats)> {
        ensure!(
            self.checkpoint_order.is_none(),
            "graph is already checkpointed"
        );
        let gradients = &self.gradients.gradient_nodes;
        let mut selected = HashSet::new();
        for &n in recompute {
            ensure!(
                self.graph.node_weight(n).is_some() && !gradients.contains(&n),
                "expected an existing forward activation, got {n:?}"
            );
            if self
                .graph
                .neighbors_directed(n, Direction::Incoming)
                .next()
                .is_some()
                && self
                    .graph
                    .neighbors(n)
                    .any(|user| !gradients.contains(&user))
            {
                selected.insert(n);
            }
        }
        if selected.is_empty() {
            return Ok((self, CheckpointStats::default()));
        }

        let original = self.checkpoint_baseline_order();
        let mut first_use = vec![usize::MAX; original.len()];
        let mut redirect = Vec::new();
        for (position, &user) in original.iter().enumerate() {
            if gradients.contains(&user) {
                for edge in self.graph.edges_directed(user, Direction::Incoming) {
                    let producer = edge.source();
                    if selected.contains(&producer) {
                        first_use[producer.index()] = first_use[producer.index()].min(position);
                        redirect.push((edge.id(), producer, user, *edge.weight()));
                    }
                }
            }
        }
        if redirect.is_empty() {
            return Ok((self, CheckpointStats::default()));
        }
        // Propagate deadlines through selected predecessors only. This gives
        // a single recomputation for shared expressions, even on fan-out.
        for &n in original.iter().rev() {
            let deadline = first_use[n.index()];
            if deadline != usize::MAX {
                for input in self.graph.neighbors_directed(n, Direction::Incoming) {
                    if selected.contains(&input) {
                        first_use[input.index()] = first_use[input.index()].min(deadline);
                    }
                }
            }
        }

        let mut sources = Vec::new();
        let mut before = vec![Vec::new(); original.len()];
        let mut replacement: Vec<_> = self.graph.node_indices().collect();
        let mut stats = CheckpointStats {
            redirected_edges: redirect.len(),
            ..Default::default()
        };
        for &n in &original {
            let deadline = first_use[n.index()];
            if deadline != usize::MAX {
                let copy = self.graph.add_node(self[n].clone());
                for (slot, input) in self.inputs(n).into_iter().enumerate() {
                    self.graph.add_edge(replacement[input.index()], copy, slot);
                }
                sources.push((copy, n));
                self.gradients.gradient_nodes.insert(copy);
                replacement[n.index()] = copy;
                before[deadline].push(copy);
                stats.recomputed_nodes += 1;
            }
        }

        // Graph uses swap-remove for edges. Remove in descending index
        // order so every pending edge ID remains valid.
        redirect.sort_unstable_by_key(|e| std::cmp::Reverse(e.0.index()));
        for &(id, _, _, _) in &redirect {
            self.graph.remove_edge(id);
        }
        for (_, producer, user, slot) in redirect {
            self.graph
                .add_edge(replacement[producer.index()], user, slot);
        }
        let mut order = Vec::with_capacity(self.len());
        for (copies, n) in before.into_iter().zip(original) {
            order.extend(copies);
            order.push(n);
        }
        self.checkpoint_order = Some(order.into());
        self.checkpoint_sources = Some(sources.into());
        ensure!(
            self.checkpoint_schedule().is_some(),
            "invalid recomputation schedule"
        );
        Ok((self, stats))
    }
}
