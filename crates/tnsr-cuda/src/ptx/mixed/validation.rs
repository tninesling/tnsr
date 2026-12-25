//! Record the loss dependency closure at lowering time. A topological schedule
//! can interleave independent derivatives with the forward pass, so cutting at
//! a single kernel ordinal is insufficient. Preserve kernel order and use the
//! current bindings after each direct-master rotation.
use super::*;
use std::{collections::HashSet, ops::Range};

pub(super) struct Plan {
    output: NodeIndex,
    needed: HashSet<NodeIndex>,
    selecting: bool,
    boundary: usize,
    ranges: Vec<Range<usize>>,
}

impl Plan {
    fn new(
        graph: &TensorGraph<f32, WithGrad>,
        output: NodeIndex,
        options: MixedOptions,
    ) -> Result<Self> {
        // Only admit rewrites whose emission order and forward/gradient split
        // are known during lowering. No subsequent multi-kernel replacement.
        let supported = MixedOptions {
            native_fp8: options.native_fp8,
            fp8_weight_cache: options.fp8_weight_cache,
            streaming_attention_layers: options.streaming_attention_layers,
            swiglu_pair_fusion: options.swiglu_pair_fusion,
            direct_master_bindings: options.direct_master_bindings,
            incremental_allocation_reuse: options.incremental_allocation_reuse,
            ..MixedOptions::default()
        };
        ensure!(options == supported, "unsupported mixed validation rewrite");
        let value = graph
            .graph
            .node_weight(output)
            .context("validation loss missing")?;
        ensure!(
            value.shape().iter().all(|&len| len == 1)
                && graph.graph.neighbors(output).next().is_none(),
            "validation requires a retained scalar sink"
        );
        let mut needed = HashSet::new();
        let mut stack = vec![output];
        while let Some(node) = stack.pop() {
            if needed.insert(node) {
                ensure!(
                    !graph.gradient_metadata().gradient_nodes.contains(&node),
                    "validation output depends on a gradient"
                );
                stack.extend(graph.inputs(node));
            }
        }
        Ok(Self {
            output,
            needed,
            selecting: false,
            boundary: 0,
            ranges: Vec::new(),
        })
    }

    pub(super) fn switching(&self, node: NodeIndex) -> bool {
        self.needed.contains(&node) != self.selecting
    }

    pub(super) fn transition(&mut self, at: usize) {
        if self.selecting && self.boundary < at {
            self.ranges.push(self.boundary..at);
        }
        self.selecting = !self.selecting;
        self.boundary = at;
    }

    pub(super) fn finish(&mut self, at: usize) {
        self.transition(at);
        self.needed = HashSet::new();
    }

    pub(super) fn total(&self) -> usize {
        self.boundary
    }
}

impl MixedExecutor {
    pub(crate) fn for_validation(
        graph: &TensorGraph<f32, WithGrad>,
        precision: MatMulPrecision,
        replay: bool,
        bindings: ResidentBindings,
        options: MixedOptions,
        output: NodeIndex,
    ) -> Result<Self> {
        let plan = Plan::new(graph, output, options)?;
        Self::prepare_with_shadows(
            graph,
            precision,
            replay,
            false,
            true,
            Some(bindings),
            options,
            HashMap::new(),
            Some(plan),
        )
    }

    /// Number of device kernels selected by the validation-only pass, excluding readback.
    pub fn validation_kernel_count(&self) -> Option<usize> {
        self.validation.as_ref().map(|p| {
            if !self.fp8_weights.valid() {
                return p.ranges.iter().map(Range::len).sum();
            }
            p.ranges
                .iter()
                .flat_map(|r| &self.kernels[r.clone()])
                .filter(|k| !self.fp8_weights.skips(k))
                .count()
        })
    }

    pub(crate) fn run_validation(
        &mut self,
        output: NodeIndex,
        history: &mut ScalarHistory,
    ) -> Result<usize> {
        self.freshness.dirty();
        // Partial launches must never authorize reading stale parameter gradients.
        self.has_run = false;
        let plan = self
            .validation
            .as_ref()
            .context("validation plan missing")?;
        ensure!(
            plan.output == output && self.uploaded,
            "unexpected validation output or missing inputs"
        );
        history.check(self, output)?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| anyhow::anyhow!("mixed stream lock poisoned"))?;
        let mut launches = 0;
        for range in &plan.ranges {
            for kernel in &self.kernels[range.clone()] {
                // A cold partial pass cannot populate the training cache since
                // derivative-only operands may not have run.
                if self.fp8_weights.valid() && self.fp8_weights.skips(kernel) {
                    continue;
                }
                kernel.run(&self.stream)?;
                launches += 1;
            }
        }
        history.enqueue(self, output)?;
        Ok(launches)
    }
}

#[cfg(test)]
mod tests;
