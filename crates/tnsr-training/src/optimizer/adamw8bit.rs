//! Host AdamW using the same packed state and update equations as ResidentAdam.
use crate::{AdamGroup, quantized::QuantizedMoments, resident::AdamUpdate};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};
use tnsr_core::{
    graph::{TensorGraph, TensorGraphNode},
    tensor::Parameter,
};

/// Blockwise 8-bit AdamW. Weights, gradients and update arithmetic are FP32.
/// With zero weight decay (the default), this implements Adam.
/// Use one optimizer per model and serialize updates with graph execution.
pub struct AdamW8bit {
    group: AdamGroup,
    step: usize,
    state: HashMap<usize, QuantizedMoments>,
}

impl AdamW8bit {
    pub fn new(learning_rate: f32) -> Result<Self> {
        Self::with_group(AdamGroup::new(learning_rate))
    }

    pub fn with_group(group: AdamGroup) -> Result<Self> {
        group.validate()?;
        Ok(Self {
            group,
            step: 0,
            state: HashMap::new(),
        })
    }

    pub fn set_learning_rate(&mut self, rate: f32) -> Result<()> {
        ensure!(rate.is_finite() && rate >= 0., "invalid Adam learning rate");
        self.group.learning_rate = rate;
        Ok(())
    }

    pub fn timestep(&self) -> usize {
        self.step
    }

    /// Total resident codes and scales, excluding update scratch and masters.
    pub fn storage_bytes(&self) -> usize {
        self.state
            .values()
            .map(QuantizedMoments::storage_bytes)
            .sum()
    }

    pub fn moments(&self, id: usize) -> Option<&QuantizedMoments> {
        self.state.get(&id)
    }

    pub fn into_moments(self) -> HashMap<usize, QuantizedMoments> {
        self.state
    }

    pub fn reset(&mut self) {
        self.state.clear();
        self.step = 0;
    }

    /// Install raw words and scales on a fresh optimizer. Resolve stable names
    /// to the new parameter handles before calling this method.
    pub fn restore_moments<'a>(
        &mut self,
        step: usize,
        entries: impl IntoIterator<Item = (&'a Parameter<f32>, QuantizedMoments)>,
    ) -> Result<()> {
        ensure!(
            self.step == 0 && self.state.is_empty(),
            "restore requires a fresh 8-bit optimizer"
        );
        ensure!(
            step > 0 && i32::try_from(step).is_ok(),
            "invalid Adam timestep"
        );
        let mut state = HashMap::new();
        for (p, pair) in entries {
            let len = pair.first().element_count();
            ensure!(
                pair.second().is_some()
                    && p.shape().iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(len)
                    && p.storage().lock()?.len() == len,
                "invalid packed Adam state for {}",
                p.id()
            );
            ensure!(
                state.insert(p.id(), pair).is_none(),
                "duplicate packed Adam parameter {}",
                p.id()
            );
        }
        ensure!(!state.is_empty(), "missing packed Adam parameters");
        self.state = state;
        self.step = step;
        Ok(())
    }

    pub fn step<G>(
        &mut self,
        graph: &TensorGraph<f32, G>,
        gradients: &HashMap<usize, Vec<f32>>,
    ) -> Result<AdamUpdate> {
        self.step_clipped(graph, gradients, 0.)
    }

    /// Clip the global norm once per step (zero disables clipping).
    /// Tied parameters contribute once. Parameters without gradients are
    /// skipped. Stage every update before publishing any weight or state.
    pub fn step_clipped<G>(
        &mut self,
        graph: &TensorGraph<f32, G>,
        gradients: &HashMap<usize, Vec<f32>>,
        max_grad_norm: f32,
    ) -> Result<AdamUpdate> {
        let mut params = BTreeMap::new();
        let mut stores = HashSet::new();
        for node in graph.graph.node_weights() {
            let TensorGraphNode::Parameter { id, data, shape } = node else {
                continue;
            };
            let Some(g) = gradients.get(id) else { continue };
            ensure!(
                !g.is_empty()
                    && shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(g.len()),
                "wrong gradient size for {id}"
            );
            if let Some((prior, _)) = params.insert(*id, (data, g)) {
                ensure!(Arc::ptr_eq(prior, data), "conflicting parameter ID {id}");
            } else {
                ensure!(
                    stores.insert(Arc::as_ptr(data)),
                    "multiple IDs share one parameter storage"
                );
            }
        }
        ensure!(
            !params.is_empty() && params.len() == gradients.len(),
            "missing or unknown Adam gradients"
        );
        let squared = params
            .values()
            .flat_map(|(_, g)| g.iter())
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>();
        ensure!(
            squared.is_finite() && squared <= f64::from(f32::MAX),
            "nonfinite or overflowing gradient norm"
        );
        let update = AdamUpdate::new(self.step, squared as f32, max_grad_norm)?;
        let mut staged = Vec::with_capacity(params.len());
        for (id, (data, g)) in params {
            let guard = data.lock()?;
            let initial;
            let moments = match self.state.get(&id) {
                Some(m) => m,
                None => {
                    initial = QuantizedMoments::zeros(g.len())?;
                    &initial
                }
            };
            let (weights, state) = moments
                .adamw_candidate(&guard, g, &self.group, &update)
                .with_context(|| format!("8-bit AdamW update for parameter {id}"))?;
            staged.push((id, guard, weights, state));
        }
        for (id, mut guard, weights, state) in staged {
            *guard = weights;
            self.state.insert(id, state);
        }
        self.step = update.timestep;
        Ok(update)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tnsr_core::tensor::TensorExpr;

    #[test]
    fn tied_weights_clip_once_and_apply_decoupled_decay() -> Result<()> {
        let p = Parameter::new(vec![2.; 256], vec![256]);
        let x = TensorExpr::from(p.clone());
        let graph = TensorGraph::from(x.clone() + x);
        let mut adam = AdamW8bit::with_group(AdamGroup {
            weight_decay: 0.1,
            ..AdamGroup::new(0.01)
        })?;
        let grads = HashMap::from([(p.id(), vec![1.; 256])]);
        let update = adam.step_clipped(&graph, &grads, 8.)?;
        assert!((update.gradient_norm - 16.).abs() < 1e-6);
        assert!((update.gradient_scale - 0.5).abs() < 1e-6);
        assert_eq!(p.revision()?, 1);
        assert!(p.values()?.iter().all(|&w| (w - 1.988).abs() < 1e-6));
        assert_eq!(adam.storage_bytes(), 520);
        let m = adam.moments(p.id()).unwrap().decode();
        assert!((m.first[0] - 0.05).abs() < 1e-6);
        assert!((m.second[0] - 0.00025).abs() < 1e-7);
        assert!(adam.set_learning_rate(f32::NAN).is_err());
        adam.set_learning_rate(0.)?;
        let before = p.values()?;
        adam.step(&graph, &grads)?;
        assert_eq!(p.values()?, before);
        adam.reset();
        assert_eq!((adam.timestep(), adam.storage_bytes()), (0, 0));
        Ok(())
    }

    #[test]
    fn failed_update_does_not_publish_earlier_candidates() -> Result<()> {
        let a = Parameter::new(vec![1.], vec![1]);
        let b = Parameter::new(vec![2.], vec![1]);
        let graph = TensorGraph::from(TensorExpr::from(a.clone()) + TensorExpr::from(b.clone()));
        let mut adam = AdamW8bit::new(0.01)?;
        let mut grads = HashMap::from([(a.id(), vec![1.]), (b.id(), vec![0.])]);
        adam.step(&graph, &grads)?;
        let before = (a.values()?, b.values()?, adam.state.clone());
        // A subnormal first moment underflows its scale after staging a.
        for bad in [vec![f32::from_bits(20)], vec![f32::NAN], vec![1., 1.]] {
            grads.insert(b.id(), bad);
            assert!(adam.step(&graph, &grads).is_err());
            assert_eq!((a.revision()?, b.revision()?, adam.timestep()), (1, 1, 1));
            assert_eq!((a.values()?, b.values()?, adam.state.clone()), before);
        }
        Ok(())
    }

    #[test]
    fn restore_validates_layout_and_rejects_duplicate_entries() -> Result<()> {
        let p = Parameter::new(vec![1.; 257], vec![257]);
        let mut adam = AdamW8bit::new(0.001)?;
        let pair = QuantizedMoments::zeros(257)?;
        assert!(
            adam.restore_moments(1, [(&p, QuantizedMoments::zeros(256)?)])
                .is_err()
        );
        assert!(
            adam.restore_moments(1, [(&p, pair.clone()), (&p, pair.clone())])
                .is_err()
        );
        assert!(adam.restore_moments(0, [(&p, pair.clone())]).is_err());
        adam.restore_moments(2, [(&p, pair.clone())])?;
        assert_eq!(adam.storage_bytes(), 536);
        assert!(adam.restore_moments(1, [(&p, pair)]).is_err());
        assert_eq!(adam.timestep(), 2);
        Ok(())
    }
}
