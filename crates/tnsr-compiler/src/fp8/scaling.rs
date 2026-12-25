//! Per-operand scale history and diagnostics for CPU graph simulation.
use super::{Node, original, reference};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tnsr_core::{
    SimpleExecutor,
    fp8::{Fp8Format, Fp8Tensor, ScaleHistory, ScaleMetrics},
    graph::{NodeIndex, TensorGraph},
    tensor::IndexInputs,
};

/// One record per unique logical source and FP8 format used by a graph run.
/// Transposed reads and checkpoint recomputations share the original record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperandMetrics {
    pub source: NodeIndex,
    pub metrics: ScaleMetrics,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Operand {
    source: usize,
    shape: [usize; 2],
    history: ScaleHistory,
}

/// Scale state for one fixed graph. Serialize alongside the matching model
/// and optimizer. Source identifiers are graph node indices, not parameter IDs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaleState {
    window: usize,
    samples: usize,
    operands: Vec<Operand>,
}

impl ScaleState {
    /// Current-sample calibration with diagnostics.
    pub fn dynamic() -> Self {
        Self {
            window: 0,
            samples: 0,
            operands: Vec::new(),
        }
    }

    /// First sample calibrates dynamically. Subsequent calls use each
    /// operand's maximum peak over the preceding successful executions.
    pub fn delayed(window: usize) -> Result<Self> {
        ensure!(window > 0, "delayed FP8 scaling needs a positive window");
        Ok(Self {
            window,
            ..Self::dynamic()
        })
    }

    pub fn samples(&self) -> usize {
        self.samples
    }
    pub fn window(&self) -> usize {
        self.window
    }
}

// A view permutation preserves all magnitudes. Stop at a cast, since it
// introduces a new rounding boundary even when it preserves the shape.
fn source<G>(graph: &TensorGraph<f32, G>, node: NodeIndex) -> Result<NodeIndex> {
    let mut current = original(graph, node);
    loop {
        match &graph[current] {
            Node::Transpose { .. } => (),
            Node::Permute { axes, .. } if axes == &[1, 0] => (),
            _ => return Ok(current),
        }
        let [input] = graph
            .inputs(current)
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid FP8 transpose"))?;
        current = original(graph, input);
    }
}

/// Simulate one CPU graph execution with a transactional update to [ScaleState].
/// As in [super::execute_with_indices], the executor retains the loss and
/// parameter gradients. Statistics count each source once per format.
pub fn execute_with_scaling<G>(
    cpu: &mut SimpleExecutor<f32>,
    graph: &TensorGraph<f32, G>,
    feeds: HashMap<String, Vec<f32>>,
    indices: IndexInputs,
    state: &mut ScaleState,
) -> Result<(Vec<f32>, Vec<OperandMetrics>)> {
    let samples = state
        .samples
        .checked_add(1)
        .context("FP8 sample count overflow")?;
    ensure!(
        state.operands.is_empty() == (state.samples == 0),
        "inconsistent FP8 sample count"
    );
    let mut old = HashMap::new();
    for slot in &state.operands {
        ensure!(
            slot.history.window() == state.window
                && slot.history.retained_peaks() == state.window.min(state.samples),
            "inconsistent FP8 scale history"
        );
        ensure!(
            old.insert((slot.source, slot.history.format()), slot)
                .is_none(),
            "duplicate FP8 scale history"
        );
    }
    let mut operands = Vec::new();
    let mut metrics = Vec::new();
    let mut scales = HashMap::new();
    let result = reference::run(
        cpu,
        graph,
        feeds,
        indices,
        |input, format: Fp8Format, values, packed_shape| {
            let source = source(graph, input)?;
            let key = (source.index(), format);
            if let Some(&config) = scales.get(&key) {
                return Fp8Tensor::quantize(values, packed_shape.to_vec(), config);
            }
            let shape: [usize; 2] = graph[source]
                .shape()
                .as_slice()
                .try_into()
                .context("expected an FP8 matrix")?;
            let mut history = if state.samples > 0 {
                let slot = old
                    .remove(&key)
                    .context("FP8 scale source or format changed")?;
                ensure!(slot.shape == shape, "FP8 scale source shape changed");
                slot.history.clone()
            } else if state.window == 0 {
                ScaleHistory::dynamic(format)
            } else {
                ScaleHistory::delayed(format, state.window)?
            };
            let (packed, stats) = history.quantize(values, packed_shape.to_vec())?;
            scales.insert(key, stats.config);
            metrics.push(OperandMetrics {
                source,
                metrics: stats,
            });
            operands.push(Operand {
                source: source.index(),
                shape,
                history,
            });
            Ok(packed)
        },
    )?;
    ensure!(
        old.is_empty(),
        "unexpected FP8 scale history for this graph"
    );
    state.samples = samples;
    state.operands = operands;
    Ok((result, metrics))
}

#[cfg(test)]
mod tests;
