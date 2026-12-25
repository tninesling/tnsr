//! Persistent FP8 cache for immutable resident master versions. Ordinary
//! activation packs and intermediate computed weights remain replay-local.
use super::*;

impl Schedule {
    pub fn cache_weights<G>(
        &mut self,
        graph: &TensorGraph<f32, G>,
        bound: impl Fn(NodeIndex) -> bool,
    ) -> Result<()> {
        for (&node, p) in &self.products {
            let ins = graph.inputs(node);
            for (src, format, transpose) in [(ins[0], p.lhs, false), (ins[1], p.rhs, true)] {
                if parameter_root(graph, src).is_some_and(&bound) {
                    self.weights.extend(keys(graph, src, format, transpose));
                }
            }
        }
        ensure!(
            !self.weights.is_empty(),
            "FP8 weight cache requires a projection of a bound resident parameter"
        );
        Ok(())
    }
}

fn parameter_root<G>(graph: &TensorGraph<f32, G>, mut node: NodeIndex) -> Option<NodeIndex> {
    loop {
        match &graph[node] {
            TensorGraphNode::Parameter { .. } => return Some(node),
            TensorGraphNode::Transpose { .. }
            | TensorGraphNode::Permute { .. }
            | TensorGraphNode::Reshape { .. }
            | TensorGraphNode::Flatten { .. }
            | TensorGraphNode::Cast { .. } => {
                let ins = graph.inputs(node);
                let [input] = ins.as_slice() else { return None };
                node = *input;
            }
            _ => return None,
        }
    }
}

#[derive(Default)]
pub(in crate::ptx::mixed) struct WeightCache {
    // Each FP8 conversion launch writes exactly one fresh allocation, the
    // final argument. Pin all outputs (including small reduction partials)
    // from allocation through the final remap and across subsequent runs.
    pinned: HashSet<u64>,
    valid: bool,
}

impl WeightCache {
    pub fn pin(&mut self, b: Binding) -> Result<()> {
        ensure!(
            self.pinned.insert(b.pointer),
            "FP8 weight cache allocation alias"
        );
        Ok(())
    }

    pub fn pinned(&self, ptr: u64) -> bool {
        self.pinned.contains(&ptr)
    }

    pub fn enabled(&self) -> bool {
        !self.pinned.is_empty()
    }

    pub fn skips(&self, k: &Kernel) -> bool {
        k.pointers.last().is_some_and(|p| self.pinned(*p))
    }

    pub fn validate(&self, kernels: &[Kernel], info: &Fp8Info) -> Result<()> {
        if !self.enabled() {
            return Ok(());
        }
        let mut outputs = HashSet::new();
        for k in kernels {
            ensure!(
                !k.zero_before.is_some_and(|b| self.pinned(b.pointer)),
                "FP8 weight cache clobbered by a clear"
            );
            if self.skips(k) {
                ensure!(
                    k.label.starts_with("fp8 ")
                        && k.zero_before.is_none()
                        && k.pointers.last().is_some_and(|&p| outputs.insert(p)),
                    "FP8 weight cache has conflicting writers"
                );
            }
        }
        ensure!(
            outputs == self.pinned
                && outputs.len() == info.weight_cache_kernels
                && outputs.len() < kernels.len(),
            "FP8 weight cache lost a conversion during scheduling"
        );
        Ok(())
    }

    // ResidentAdam publishes a new Arc on every successful update or host
    // import. A retired CUDA address may recur in a graph variant. Only
    // matching Arc identities, never raw CUDA addresses, allow a cache hit.
    pub fn refresh<T>(
        &mut self,
        known: &HashMap<NodeIndex, Weak<T>>,
        next: &HashMap<NodeIndex, Arc<T>>,
    ) {
        if self.valid
            && (known.len() != next.len()
                || !next.iter().all(|(id, lease)| {
                    known
                        .get(id)
                        .is_some_and(|old| Weak::ptr_eq(old, &Arc::downgrade(lease)))
                }))
        {
            self.valid = false;
        }
    }

    pub fn valid(&self) -> bool {
        self.valid
    }

    pub fn complete(&mut self, info: &mut Fp8Info) {
        if self.enabled() {
            if self.valid {
                info.weight_cache_hits = info.weight_cache_hits.saturating_add(1);
            } else {
                info.weight_cache_misses = info.weight_cache_misses.saturating_add(1);
            }
            self.valid = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::resident::{AdamGroup, ResidentAdam};
    use crate::tensor::{Parameter, TensorExpr};

    fn graph(x: &Parameter<f32>, w: &Parameter<f32>) -> (TensorGraph<f32, WithGrad>, NodeIndex) {
        let input = TensorExpr::input("offset", vec![32, 64]);
        // Even though the activation depends on x it must never be cached.
        let act = (TensorExpr::from(x.clone()) + input).cast(ValueDType::BF16);
        let matrix = TensorExpr::from(w.clone())
            .cast(ValueDType::BF16)
            .transpose();
        let y = act.matmul(matrix).cast(ValueDType::F32);
        let mut graph = TensorGraph::new();
        let loss = graph.add_expr(&(y.clone() * y).mean_all(), false);
        (graph.with_gradients(loss), loss)
    }

    #[test]
    fn cached_weights_are_parameter_views_only_and_pinned_once() -> Result<()> {
        let (x, w) = super::super::tests::matrices();
        let (graph, _) = graph(&x, &w);
        for validation in [false, true] {
            let mut schedule = Schedule::new(&graph, true, validation)?;
            assert!(schedule.cache_weights(&graph, |_| false).is_err());
            schedule.cache_weights(&graph, |_| true)?;
            let (plain, plain_bytes) = estimate_fp8_training(&graph, validation)?;
            let (cached, bytes) = estimate_fp8_training_with_cache(&graph, validation, true)?;
            assert_eq!(plain.weight_cache_bytes, 0);
            assert_eq!(cached.cached_weight_packs, 2);
            assert_eq!(
                cached.cached_weight_calibrations,
                if validation { 2 } else { 1 }
            );
            assert_eq!(cached.packs, 6);
            assert_eq!(cached.calibrations, plain.calibrations);
            assert!(cached.weight_cache_bytes > 2 * 96 * 64);
            assert!(bytes > plain_bytes);
            assert!(bytes <= plain_bytes + cached.weight_cache_bytes);
            assert_eq!(cached.weight_cache_hits + cached.weight_cache_misses, 0);
            for &key in &schedule.weights {
                let id = match key {
                    Key::Scale(id, _) | Key::Words(id, _, _) => id,
                };
                let root = parameter_root(&graph, id).unwrap();
                assert!(matches!(&graph[root],TensorGraphNode::Parameter{id,..} if *id==w.id()));
            }
        }
        Ok(())
    }

    #[test]
    fn rotating_master_invalidates_even_if_address_value_repeats() -> Result<()> {
        let mut cache = WeightCache::default();
        let mut info = Fp8Info::default();
        let output = Binding {
            pointer: 123,
            len: 1,
            dtype: DType::F32,
        };
        cache.pin(output)?;
        assert!(cache.pin(output).is_err());
        let id = NodeIndex::new(44);
        let old = Arc::new(77_u64);
        let known = HashMap::from([(id, Arc::downgrade(&old))]);
        let same = HashMap::from([(id, old.clone())]);
        cache.refresh(&known, &same);
        assert!(!cache.valid());
        cache.complete(&mut info);
        cache.refresh(&known, &same);
        assert!(cache.valid());
        cache.complete(&mut info);
        let replacement = HashMap::from([(id, Arc::new(77_u64))]);
        cache.refresh(&known, &replacement);
        assert!(!cache.valid());
        cache.complete(&mut info);
        assert_eq!((info.weight_cache_hits, info.weight_cache_misses), (1, 2));
        cache.refresh(&known, &HashMap::new());
        assert!(!cache.valid());
        Ok(())
    }

    #[test]
    #[ignore = "requires SM89+ GPU"]
    fn fp8_weight_cache_matches_uncached_microbatches_and_updated_masters() -> Result<()> {
        for replay in [false, true] {
            for direct in [false, true] {
                let (x, w) = super::super::tests::matrices();
                let (graph, loss) = graph(&x, &w);
                let params = vec![(x.clone(), 0), (w.clone(), 0)];
                let groups = vec![AdamGroup::new(0.001)];
                let mut owner = if replay {
                    ResidentAdam::new_with_graph_replay(params, groups)?
                } else {
                    ResidentAdam::new(params, groups)?
                };
                owner.begin_step()?;
                let make = |cache| {
                    owner.mixed_executor_with_validation(
                        &graph,
                        MatMulPrecision::Tf32x3,
                        MixedOptions {
                            native_fp8: true,
                            fp8_weight_cache: cache,
                            direct_master_bindings: direct,
                            incremental_allocation_reuse: true,
                            ..Default::default()
                        },
                        loss,
                    )
                };
                let mut cached = make(true)?;
                let mut plain = make(false)?;
                let mut history = cached.scalar_history(1)?;
                let inputs = |offset| HashMap::from([("offset".into(), vec![offset; 32 * 64])]);
                // A partial validation leaves the next complete training run cold.
                owner.validate_mixed(
                    &mut cached,
                    &graph,
                    inputs(0.),
                    HashMap::new(),
                    loss,
                    &mut history,
                )?;
                let initial = history.drain()?[0];
                for step in 0..4 {
                    if step == 3 {
                        w.set_values(w.values()?.into_iter().map(|x| x * 0.5).collect())?;
                    }
                    owner.begin_step()?;
                    for (i, offset) in [0., 0.5].into_iter().enumerate() {
                        for executor in [&mut cached, &mut plain] {
                            owner.accumulate_mixed(
                                executor,
                                &graph,
                                inputs(offset),
                                HashMap::new(),
                            )?;
                        }
                        if step == 0 && i == 0 {
                            assert_eq!(cached.read(loss)?[0].to_bits(), initial.to_bits());
                        }
                        assert_eq!(cached.read(loss)?, plain.read(loss)?);
                        assert_eq!(cached.gradients(&graph)?, plain.gradients(&graph)?);
                        let info = cached.info();
                        assert_eq!(info.fp8.weight_cache_hits, step + i);
                        assert_eq!(info.fp8.weight_cache_misses, step + 1);
                        assert_eq!(
                            info.kernels + i * info.fp8.weight_cache_kernels,
                            plain.info().kernels
                        );
                        assert_eq!(info.kernels, cached.kernel_labels().len());
                    }
                    owner.step(1.)?;
                }
            }
        }
        Ok(())
    }
}
