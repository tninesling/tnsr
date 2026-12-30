//! Compare proposed training graphs before creating a device context.
use crate::{
    AdamGroup, MomentStorage, mixed::value_dtypes, quantized::BLOCK_SIZE, resident::ResidentLayout,
};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, sync::Arc};
use tnsr_core::{
    graph::{NodeIndex, TensorGraph, TensorGraphNode, WithGrad, liveness},
    tensor::{Parameter, ValueDType},
};

/// Peak logical payload in graph order, including checkpoint replay and pinned
/// outputs. Master parameters are charged separately. Views are counted as
/// materialized, including intermediates a streaming kernel may eliminate.
/// This estimate excludes allocator slack and backend-specific workspaces.
pub fn logical_peak_bytes<G>(graph: &TensorGraph<f32, G>) -> Result<usize> {
    scheduled_peak_bytes(graph, |_, allocation| allocation)
}

/// One tensor's logical storage, inclusive of both topological positions.
#[derive(Debug, Clone, Copy)]
pub struct LiveTensor {
    pub first: usize,
    pub last: usize,
    pub bytes: usize,
}

/// Apply a backend's proven lifetime changes before taking the high-water mark.
/// Use zero bytes for elided nodes. The default lifetime pins all graph sinks.
pub fn scheduled_peak_bytes<G>(
    graph: &TensorGraph<f32, G>,
    adjust: impl Fn(NodeIndex, LiveTensor) -> LiveTensor,
) -> Result<usize> {
    let order = graph.toposort();
    let live = liveness::analyze(graph, &order);
    let dtypes = value_dtypes(graph);
    let bytes = |node| -> Result<usize> {
        if matches!(graph[node], TensorGraphNode::Parameter { .. }) {
            return Ok(0);
        }
        let width = match dtypes.get(&node) {
            Some(ValueDType::BF16) => 2usize,
            _ => 4, // Includes u32 index sources.
        };
        graph[node].shape().iter().try_fold(width, |n, &d| {
            n.checked_mul(d).context("graph tensor size overflow")
        })
    };
    let mut events = vec![(0usize, 0usize); order.len()];
    for (first, &node) in order.iter().enumerate() {
        let last = if live.is_pinned(node) {
            order.len() - 1
        } else {
            live.last_use(node).context("missing graph lifetime")?
        };
        let a = adjust(
            node,
            LiveTensor {
                first,
                last,
                bytes: bytes(node)?,
            },
        );
        ensure!(
            a.first <= a.last && a.last < events.len(),
            "invalid scheduled lifetime"
        );
        events[a.first].0 = sum(&[events[a.first].0, a.bytes])?;
        events[a.last].1 = sum(&[events[a.last].1, a.bytes])?;
    }
    let (mut peak, mut current) = (0, 0usize);
    for (allocated, freed) in events {
        current = sum(&[current, allocated])?;
        peak = peak.max(current);
        current = current
            .checked_sub(freed)
            .context("invalid graph liveness")?;
    }
    Ok(peak)
}

/// Device payload estimate for one mixed executor and one resident optimizer.
/// Counts current and unpublished updates. Add a separate reserve for the
/// runtime, reductions, allocator, other executors and unrelated device use.
/// A logical estimate can fall above or below measured device usage.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct TrainingFootprint {
    pub graph_bytes: usize,
    pub weights_bytes: usize,
    pub gradients_bytes: usize,
    pub moments_bytes: usize,
    pub scratch_bytes: usize,
}

fn sum(parts: &[usize]) -> Result<usize> {
    parts.iter().try_fold(0usize, |n, &part| {
        n.checked_add(part).context("payload size overflow")
    })
}

fn bytes(count: usize, width: usize) -> Result<usize> {
    count
        .checked_mul(width)
        .context("payload byte count overflow")
}

impl TrainingFootprint {
    /// Use the same parameter list and Muon matrix IDs as the resident
    /// optimizer. Supply the graph after applying the chosen checkpoint policy
    /// and microbatch shape. Ordinary AdamW uses an empty Muon list.
    pub fn estimate(
        graph: &TensorGraph<f32, WithGrad>,
        parameters: Vec<(Parameter<f32>, usize)>,
        groups: &[AdamGroup],
        muon_ids: &[usize],
        packed: bool,
    ) -> Result<Self> {
        Self::estimate_with_storage(
            graph,
            parameters,
            groups,
            muon_ids,
            if packed {
                MomentStorage::Packed
            } else {
                MomentStorage::Dense
            },
        )
    }

    /// Estimate with the exact workspace policy used by the resident owner.
    pub fn estimate_with_storage(
        graph: &TensorGraph<f32, WithGrad>,
        parameters: Vec<(Parameter<f32>, usize)>,
        groups: &[AdamGroup],
        muon_ids: &[usize],
        storage: MomentStorage,
    ) -> Result<Self> {
        let packed = storage != MomentStorage::Dense;
        // Mirror the alignment and health reduction width in ResidentAdam.
        let (layout, variance) =
            ResidentLayout::with_muon(parameters, groups, 256, 1024, muon_ids)?;
        ensure!(
            u32::try_from(layout.padded_len).is_ok(),
            "resident layout exceeds device range"
        );
        let gradients = &graph.gradient_metadata().param_to_grad;
        ensure!(
            gradients.len() == layout.parameters.len()
                && layout
                    .parameters
                    .iter()
                    .all(|p| gradients.contains_key(&p.parameter.id())),
            "graph and optimizer parameter IDs differ"
        );
        let slots: HashMap<_, _> = layout
            .parameters
            .iter()
            .map(|s| (s.parameter.id(), &s.parameter))
            .collect();
        for node in graph.graph.node_weights() {
            if let TensorGraphNode::Parameter { id, data, shape } = node {
                let p = slots.get(id).context("missing resident parameter")?;
                ensure!(
                    p.shape() == shape && Arc::ptr_eq(data, &p.storage()),
                    "graph and optimizer parameter storage differ"
                );
            }
        }
        let mut packed_words = 0;
        let (mut matrix, mut gram) = (0, 0);
        for slot in &layout.parameters {
            let len = slot.range.len();
            let adam = slot.range.end <= variance;
            if !adam {
                let shape = slot.parameter.shape();
                matrix = matrix.max(len);
                let side = shape[0].min(shape[1]);
                gram = gram.max(side.checked_mul(side).context("Muon Gram size overflow")?);
            }
            if packed {
                // One u32 per four values, plus an f32 scale per block.
                // Blocks begin at the start of each individual parameter.
                let words = sum(&[len.div_ceil(4), len.div_ceil(BLOCK_SIZE)])?;
                packed_words = sum(&[packed_words, words, if adam { words } else { 0 }])?;
            }
        }
        let len = layout.parameters.last().context("empty layout")?.range.end;
        let (m, v) = layout.moment_lengths(variance, storage);
        let (moments, codec) = if packed {
            // FP32 decode/encode scratch is reused across all parameters.
            (packed_words, sum(&[m, v])?)
        } else {
            (sum(&[m, v])?, 0)
        };
        // Two FP32 master copies and moment sets. Muon shares two matrices
        // and two Gram buffers across updates.
        let plan = Self {
            graph_bytes: logical_peak_bytes(graph)?,
            weights_bytes: bytes(len, 8)?,
            gradients_bytes: bytes(layout.padded_len, 4)?,
            moments_bytes: bytes(moments, 8)?,
            scratch_bytes: bytes(sum(&[codec, matrix, gram])?, 8)?,
        };
        plan.total_bytes()?;
        Ok(plan)
    }

    pub fn total_bytes(&self) -> Result<usize> {
        sum(&[
            self.graph_bytes,
            self.weights_bytes,
            self.gradients_bytes,
            self.moments_bytes,
            self.scratch_bytes,
        ])
    }
}

/// All quantities are in bytes. The caller chooses headroom and candidate order.
#[derive(Clone, Copy, Debug)]
pub struct MemoryBudget {
    available: usize,
}

impl MemoryBudget {
    pub fn new(capacity: usize, reserve: usize) -> Result<Self> {
        ensure!(reserve < capacity, "reserve leaves no memory available");
        Ok(Self {
            available: capacity - reserve,
        })
    }

    /// Index of the first candidate estimated to fit. Supply options in order
    /// of preference, e.g. large batches first, then smaller or replayed ones.
    /// A `None` result means no candidate fits, and overflow is an error.
    pub fn select(&self, candidates: &[TrainingFootprint]) -> Result<Option<usize>> {
        let mut first = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if candidate.total_bytes()? <= self.available && first.is_none() {
                first = Some(index);
            }
        }
        Ok(first)
    }
}

#[cfg(test)]
mod tests;
