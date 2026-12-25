//! Choose the materialization boundary between two scalar pointwise programs.
//! The primal and its derivative come from the caller's graph. No algebraic
//! rewriting is involved, including in the repeated part of the derivative.
use std::collections::HashSet;

use anyhow::{Context, Result, ensure};

use crate::graph::{NodeIndex, TensorGraph};
use crate::plan::fusion_features::{live_values, operation_weight};
use crate::tile::{F32Pointwise, TileIR};
use crate::{DType, FusionCost, FusionFeatures, FusionScorer};

/// A pair of contiguous F32 kernels. Forward takes the operands in caller
/// order and returns the forward value followed by `saved`. Backward takes
/// the same operands, the incoming derivative, then `saved` in that order,
/// and returns the requested gradients in caller order.
#[derive(Debug)]
pub struct PointwisePlan {
    pub saved: Vec<NodeIndex>,
    pub features: [FusionFeatures; 2],
    pub cost: FusionCost,
    pub candidate_count: usize,
    programs: [F32Pointwise; 2],
    shape: Vec<usize>,
}

impl PointwisePlan {
    /// Price all cuts of up to five shared values. For larger frontiers use
    /// five contiguous groups in program order, keeping search at 32 pairs.
    /// The first candidate retains every directly required intermediate and
    /// wins ties. Scalar templates can be applied across a larger domain.
    pub fn select<G>(
        graph: &TensorGraph<f32, G>,
        inputs: &[NodeIndex],
        forward: NodeIndex,
        incoming: NodeIndex,
        gradients: &[NodeIndex],
        shape: &[usize],
        scorer: &dyn FusionScorer,
    ) -> Result<Self> {
        ensure!(
            !inputs.is_empty() && !gradients.is_empty(),
            "missing pointwise bindings"
        );
        ensure!(
            !shape.is_empty() && !shape.contains(&0),
            "empty pointwise domain"
        );
        let bytes = shape
            .iter()
            .try_fold(size_of::<f32>(), |n, &d| n.checked_mul(d))
            .context("pointwise storage size overflow")?;
        let primal = F32Pointwise::extract(graph, inputs, &[forward])?;
        ensure!(
            primal.shape() == shape || primal.shape().iter().all(|&d| d == 1),
            "pointwise shape mismatch"
        );

        let mut backward_inputs = inputs.to_vec();
        backward_inputs.push(incoming);
        // Stop at the first primal operation on each backward path. Interior
        // nodes need no storage unless another path uses them directly.
        let shared: Vec<_> = primal
            .operations()
            .iter()
            .map(|op| op.node)
            .filter(|&node| node != forward)
            .collect();
        let primal_nodes: HashSet<_> = shared.iter().copied().collect();
        let cut =
            F32Pointwise::extract(graph, &[&backward_inputs[..], &shared].concat(), gradients)?;
        ensure!(
            primal.shape() == cut.shape(),
            "forward and derivative shapes differ"
        );
        let used = cut.used_inputs().collect::<HashSet<_>>();
        ensure!(used.contains(&incoming), "incoming derivative is unused");
        let frontier: Vec<_> = shared.into_iter().filter(|n| used.contains(n)).collect();

        let groups = frontier.len().min(5);
        let candidate_count = 1usize << groups;
        let mut best: Option<Self> = None;
        for mask in (0..candidate_count).rev() {
            let saved: Vec<_> = frontier
                .iter()
                .enumerate()
                .filter_map(|(i, &node)| {
                    let group = i * groups / frontier.len();
                    (mask & (1 << group) != 0).then_some(node)
                })
                .collect();
            let outputs = [&[forward][..], &saved].concat();
            let bindings = [&backward_inputs[..], &saved].concat();
            let fwd = F32Pointwise::extract(graph, inputs, &outputs)?;
            let bwd = F32Pointwise::extract(graph, &bindings, gradients)?;
            let mut features = [
                kernel_features(graph, &fwd, shape, bytes, outputs.len()),
                kernel_features(graph, &bwd, shape, bytes, gradients.len()),
            ];
            features[0].intermediate_bytes = bytes.saturating_mul(saved.len());
            features[1].repeated_operations = bwd
                .operations()
                .iter()
                .filter(|op| primal_nodes.contains(&op.node) || op.node == forward)
                .map(|op| operation_weight(&graph[op.node]))
                .sum::<usize>()
                .saturating_mul(features[1].active_threads);
            let cost = scorer.score(&features);
            if best
                .as_ref()
                .is_none_or(|p| cost.total_ns() < p.cost.total_ns())
            {
                best = Some(Self {
                    saved,
                    features,
                    cost,
                    candidate_count,
                    programs: [fwd, bwd],
                    shape: shape.to_vec(),
                });
            }
        }
        best.context("no pointwise candidates")
    }

    /// Values in each scalar program, including literals and operand loads.
    pub fn scalar_values(&self) -> [usize; 2] {
        self.programs.each_ref().map(F32Pointwise::operation_count)
    }

    /// Lower only the winning pair to the shared tile representation.
    pub fn lower(&self, forward_name: &str, backward_name: &str) -> Result<(TileIR, TileIR)> {
        Ok((
            self.programs[0].lower(forward_name, &self.shape)?,
            self.programs[1].lower(backward_name, &self.shape)?,
        ))
    }
}

fn kernel_features<G>(
    graph: &TensorGraph<f32, G>,
    program: &F32Pointwise,
    shape: &[usize],
    bytes: usize,
    outputs: usize,
) -> FusionFeatures {
    let members: Vec<_> = program.operations().iter().map(|op| op.node).collect();
    let elements = bytes / size_of::<f32>();
    let loads = program.used_inputs().count();
    FusionFeatures {
        storage_dtype: Some(DType::F32),
        logical_shape: shape.to_vec(),
        launches: 1,
        traffic_bytes: bytes.saturating_mul(loads + outputs),
        unique_input_bytes: bytes.saturating_mul(loads),
        output_bytes: bytes.saturating_mul(outputs),
        weighted_operations: members
            .iter()
            .map(|&n| operation_weight(&graph[n]))
            .sum::<usize>()
            .saturating_mul(elements),
        address_operations: elements.saturating_mul(loads),
        estimated_registers_per_thread: 16 + live_values(graph, &members) * 2,
        threads_per_block: 256,
        active_threads: elements,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AnalyticalFusionScorer;
    use crate::graph::TensorGraphNode;
    use crate::tensor::{Parameter, TensorExpr};

    fn power(n: usize, scorer: &dyn FusionScorer) -> Result<PointwisePlan> {
        let x = Parameter::new(vec![0.5f32], vec![1]);
        let expr = (1..n).fold(TensorExpr::from(x.clone()), |z, _| z * x.clone());
        let mut graph = TensorGraph::new();
        let output = graph.add_expr(&expr, false);
        let incoming = NodeIndex::new(graph.len());
        let graph = graph.with_gradients(output);
        let dx = graph.gradient_metadata().param_to_grad[&x.id()];
        let input = graph
            .graph
            .node_indices()
            .find(|&i| matches!(graph[i], TensorGraphNode::Parameter { .. }))
            .unwrap();
        PointwisePlan::select(&graph, &[input], output, incoming, &[dx], &[4096], scorer)
    }

    struct Keep(Option<usize>);
    impl FusionScorer for Keep {
        fn score(&self, pair: &[FusionFeatures]) -> FusionCost {
            assert_eq!(pair.len(), 2);
            let count = pair[0].intermediate_bytes / (4096 * size_of::<f32>());
            FusionCost {
                traffic_ns: self.0.map_or(0, |k| count.abs_diff(k)),
                ..Default::default()
            }
        }
    }

    #[test]
    fn pointwise_search_compares_partial_and_full_replay() -> Result<()> {
        let retained = power(4, &Keep(None))?;
        let partial = power(4, &Keep(Some(1)))?;
        let replay = power(4, &AnalyticalFusionScorer::default())?;
        assert_eq!(retained.candidate_count, 4);
        assert_eq!(retained.saved.len(), 2);
        assert_eq!(retained.features[1].repeated_operations, 0);
        assert_eq!(partial.saved.len(), 1);
        assert!(replay.saved.is_empty());
        assert_eq!(replay.features[1].repeated_operations, 2 * 4096);
        for plan in [retained, partial, replay] {
            let (forward, backward) = plan.lower("power", "power_gradient")?;
            assert_eq!(forward.params.len(), 2 + plan.saved.len());
            assert_eq!(backward.params.len(), 3 + plan.saved.len());
            assert_eq!(
                plan.features[0].traffic_bytes,
                (2 + plan.saved.len()) * 4096 * 4
            );
        }
        Ok(())
    }

    #[test]
    fn pointwise_search_is_bounded_including_empty_frontiers() -> Result<()> {
        assert_eq!(power(2, &Keep(None))?.candidate_count, 1);
        let wide = power(10, &Keep(None))?;
        assert_eq!(wide.candidate_count, 32);
        assert_eq!(wide.saved.len(), 8);
        assert!(power(10, &Keep(Some(0)))?.saved.is_empty());
        Ok(())
    }

    #[test]
    fn pointwise_rejects_reductions_and_invalid_domains_before_scoring() {
        struct MustNotScore;
        impl FusionScorer for MustNotScore {
            fn score(&self, _: &[FusionFeatures]) -> FusionCost {
                panic!("illegal plan reached profitability scoring")
            }
        }
        let mut graph = TensorGraph::new();
        let x = TensorExpr::input("x", vec![8]);
        let r = graph.add_expr(&x.reduce_sum(0), false);
        let input = graph.inputs(r)[0];
        let seed = graph.add_expr(&TensorExpr::input("dy", vec![8]), false);
        for shape in [&[8][..], &[0], &[usize::MAX, 2]] {
            assert!(
                PointwisePlan::select(&graph, &[input], r, seed, &[seed], shape, &MustNotScore)
                    .is_err()
            );
        }
    }
}
