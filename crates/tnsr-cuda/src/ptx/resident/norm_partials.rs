//! Opt-in first-overwrite accumulation with the original global norm row tree.
//!
//! Rows split by parameter boundaries are repaired from the stored gradient buffer;
//! arbitrary per-parameter partial sums would change floating-point association.
use crate::graph::{NodeIndex, TensorGraph, TensorGraphNode};
use crate::ptx::{PtxExecutor, PtxReductionMode};
use crate::tensor::{Input, TensorExpr};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::{
    collections::{BTreeSet, HashMap},
    ops::Range,
    sync::{Arc, Mutex},
};

/// Owner-side experimental norm accounting; pool peaks are reported separately.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GradientNormPartialsStatus {
    pub enabled: bool,
    pub last_step_used: bool,
    pub rows: usize,
    pub repair_rows: usize,
    pub workspace_bytes: usize,
}

pub(super) use tnsr_cuda_kernels::norm::{ROW_ELEMENTS, ROW_THREADS, accumulate_ir, repair_ir};
#[derive(Clone, Debug)]
pub(super) struct PartialLayout {
    pub ranges: Vec<Range<usize>>,
    pub padded_len: usize,
    pub rows: usize,
    pub repair_rows: Vec<u32>,
}
impl PartialLayout {
    pub fn new(ranges: Vec<Range<usize>>, padded_len: usize) -> Result<Self> {
        ensure!(!ranges.is_empty(), "norm partials require parameter ranges");
        let mut end = 0;
        let mut repair = BTreeSet::new();
        for range in &ranges {
            ensure!(
                range.start == end && range.end > range.start,
                "norm parameter ranges must cover storage contiguously"
            );
            if range.start % ROW_ELEMENTS != 0 {
                repair.insert(u32::try_from(range.start / ROW_ELEMENTS)?);
            }
            end = range.end;
        }
        let expected = end
            .checked_add(ROW_ELEMENTS - 1)
            .context("norm padding overflow")?
            / ROW_ELEMENTS
            * ROW_ELEMENTS;
        ensure!(
            padded_len == expected && padded_len <= u32::MAX as usize,
            "norm padding must be the minimal 1024-element extent"
        );
        if end % ROW_ELEMENTS != 0 {
            repair.insert(u32::try_from(end / ROW_ELEMENTS)?);
        }
        Ok(Self {
            ranges,
            padded_len,
            rows: padded_len / ROW_ELEMENTS,
            repair_rows: repair.into_iter().collect(),
        })
    }
    pub fn accumulation_config(&self, parameter: usize) -> Result<LaunchConfig> {
        let r = self
            .ranges
            .get(parameter)
            .context("norm parameter absent")?;
        let rows = r.end.div_ceil(ROW_ELEMENTS) - r.start / ROW_ELEMENTS;
        Ok(LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (ROW_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        })
    }
}

/// Only the completed first successful overwrite attempt may supply norm rows.
/// ResidentAdam remains responsible for rejecting an invalid interval entirely.
#[derive(Default, Debug)]
pub(super) struct Validity {
    attempts: usize,
    valid: bool,
}
impl Validity {
    pub fn begin_step(&mut self) {
        self.attempts = 0;
        self.valid = false;
    }
    pub fn begin_accumulation(
        &mut self,
        enabled: bool,
        first_overwrite: bool,
        pending_zero: bool,
    ) -> bool {
        let generate = enabled && first_overwrite && pending_zero && self.attempts == 0;
        self.valid = false;
        self.attempts = self.attempts.saturating_add(1);
        generate
    }
    pub fn finish_accumulation(&mut self, generated: bool, success: bool) {
        self.valid = generated && success && self.attempts == 1;
    }
    pub fn single_attempt(&self) -> bool {
        self.attempts == 1
    }
    pub fn valid(&self) -> bool {
        self.valid && self.attempts == 1
    }
}
/// Literal old second stage: reduce [R,1] along axis zero. Do NOT route through
/// Reduction::new(R,false), whose extra reshape would introduce another tree.
pub(super) fn second_stage_graph(rows: usize) -> Result<(TensorGraph<f32>, NodeIndex, NodeIndex)> {
    ensure!(rows > 0, "norm rows cannot be empty");
    let input: TensorExpr<f32> = Input::new("resident_buffer", vec![rows, 1]).into();
    let graph: TensorGraph<f32> = input.reduce_sum(0).into();
    let source = graph
        .graph
        .node_indices()
        .find(|&n| matches!(graph[n], TensorGraphNode::Input { .. }))
        .context("norm partial input absent")?;
    let output = *graph
        .toposort()
        .last()
        .context("norm partial output absent")?;
    Ok((graph, source, output))
}
struct SecondStage {
    pub executor: PtxExecutor,
    graph: TensorGraph<f32>,
    input: NodeIndex,
    output: NodeIndex,
}
impl SecondStage {
    fn new(stream: Arc<CudaStream>, gate: Arc<Mutex<()>>, rows: usize) -> Result<Self> {
        let (graph, input, output) = second_stage_graph(rows)?;
        Ok(Self {
            executor: PtxExecutor::with_stream(stream, PtxReductionMode::DeterministicTree, gate)?,
            graph,
            input,
            output,
        })
    }
    fn run(&mut self, partials: Arc<CudaSlice<f32>>) -> Result<f32> {
        self.executor.run_device(
            &self.graph,
            HashMap::new(),
            HashMap::from([(self.input, partials)]),
        )?;
        let value = self
            .executor
            .get_value(self.output)
            .context("norm partial readback absent")?;
        ensure!(value.len() == 1, "norm partial result must be scalar");
        Ok(value[0])
    }
}
pub(super) struct Workspace {
    pub layout: PartialLayout,
    gate: Arc<Mutex<()>>,
    partials: Arc<CudaSlice<f32>>,
    rows: Option<CudaSlice<u32>>,
    repair: Option<super::kernels::Kernels>,
    second: SecondStage,
}
impl Workspace {
    pub fn new(
        stream: &Arc<CudaStream>,
        gate: Arc<Mutex<()>>,
        layout: PartialLayout,
    ) -> Result<Self> {
        let preparation_gate = gate.clone();
        let _guard = preparation_gate
            .lock()
            .map_err(|_| anyhow::anyhow!("norm workspace stream lock poisoned"))?;
        let partials = Arc::new(stream.alloc_zeros(layout.rows)?);
        let (rows, repair) = if layout.repair_rows.is_empty() {
            (None, None)
        } else {
            (
                Some(stream.memcpy_stod(&layout.repair_rows)?),
                Some(super::kernels::Kernels::compile(
                    stream.context(),
                    vec![repair_ir()?],
                )?),
            )
        };
        let second = SecondStage::new(stream.clone(), gate.clone(), layout.rows)?;
        Ok(Self {
            layout,
            gate,
            partials,
            rows,
            repair,
            second,
        })
    }
    pub fn partials_mut(&mut self) -> Result<&mut CudaSlice<f32>> {
        Arc::get_mut(&mut self.partials).context("resident norm partials borrowed")
    }
    pub fn run(&mut self, stream: &Arc<CudaStream>, gradients: &CudaSlice<f32>) -> Result<f32> {
        ensure!(
            gradients.len() == self.layout.padded_len,
            "resident norm gradient extent changed"
        );
        if let (Some(rows), Some(kernels)) = (&self.rows, &self.repair) {
            let gate = self.gate.clone();
            let _guard = gate
                .lock()
                .map_err(|_| anyhow::anyhow!("norm repair stream lock poisoned"))?;
            let function = kernels.module.load_function(&kernels.names[0])?;
            let mut launch = stream.launch_builder(&function);
            let target =
                Arc::get_mut(&mut self.partials).context("norm partial repair target borrowed")?;
            launch.arg(gradients).arg(rows).arg(target);
            // SAFETY: owner retains all three exact extents on its ordered
            // stream; layout contains unique in-bounds rows, each CTA writes
            // one disjoint partial. All gradient writes precede this launch.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (u32::try_from(self.layout.repair_rows.len())?, 1, 1),
                    block_dim: (ROW_THREADS as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
        }
        self.second.run(self.partials.clone())
    }
    pub fn last_launches(&self) -> usize {
        usize::from(self.repair.is_some())
            + self.second.executor.execution_metrics().kernel_launches
    }
}
#[cfg(test)]
mod tests;
