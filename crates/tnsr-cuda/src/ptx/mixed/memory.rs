//! Rebind private intermediates by their complete captured-kernel lifetimes.
use super::*;
use std::collections::HashSet;

use tnsr_training::memory::{Allocation, plan_slots_profiled};

// Use two instants per launch. Ordinary kernels retain a single inclusive
// lifetime for all arguments. A proven same-lane pointwise kernel can finish
// its reads before its writes without any cross-thread dependencies.
fn kernel_uses(
    step: usize,
    pointers: &[u64],
    zero_before: Option<u64>,
    pointwise_inputs: Option<usize>,
) -> impl Iterator<Item = (usize, u64)> + '_ {
    let early_reads = if zero_before.is_none() {
        pointwise_inputs.unwrap_or_default()
    } else {
        0
    };
    pointers
        .iter()
        .copied()
        .chain(zero_before)
        .enumerate()
        .map(move |(i, p)| (2 * step + usize::from(i >= early_reads), p))
}

impl MixedExecutor {
    pub(super) fn reuse_intermediates<G>(
        &mut self,
        graph: &TensorGraph<f32, G>,
        future: &HashSet<NodeIndex>,
        previous_retained_bytes: usize,
    ) -> Result<usize> {
        self.freshness.dirty();
        self.borrowed_prefixes.clear();
        if let Some(preparation) = &mut self.attention_training_preparation {
            preparation.capture(&self.values, &self.kernels);
        }
        if let Some(preparation) = &mut self.online_attention_pair_preparation {
            preparation.capture_before_reuse(&self.values, &self.kernels);
        }
        // Resident consumers read graph sinks after execution. Sources retain
        // stable addresses for feed uploads and immutable constant caching.
        let retained: HashSet<_> = graph
            .graph
            .node_indices()
            .filter(|n| {
                self.sources.contains_key(n)
                    || graph
                        .graph
                        .neighbors_directed(*n, petgraph::Direction::Outgoing)
                        .next()
                        .is_none()
            })
            .collect();
        let pinned: HashSet<_> = retained
            .iter()
            .filter_map(|n| self.values.get(n).map(|v| v.binding.pointer))
            .collect();
        let live: HashSet<_> = future
            .iter()
            .filter_map(|node| self.values.get(node).map(|v| v.binding.pointer))
            .chain(self.fp8_saved.values().map(|b| b.pointer))
            .collect();
        for program in &mut self.programs {
            if let Some(p) = program.downcast_mut::<Program<F32>>() {
                self.buffers.extend(p.drain_storage());
            }
            if let Some(p) = program.downcast_mut::<Program<BF16>>() {
                self.buffers.extend(p.drain_storage());
            }
        }
        let end = self
            .kernels
            .len()
            .checked_mul(2)
            .context("mixed kernel timeline overflow")?;
        let allocations: Vec<_> = self
            .buffers
            .iter()
            .map(|buffer| {
                let binding = binding(buffer, &self.stream);
                Allocation {
                    id: binding.pointer,
                    elements: binding.len,
                    dtype: binding.dtype,
                    pinned: pinned.contains(&binding.pointer)
                        || self.fp8_weights.pinned(binding.pointer),
                    future_live: live.contains(&binding.pointer),
                }
            })
            .collect();
        let uses = self.kernels.iter().enumerate().flat_map(|(step, kernel)| {
            kernel_uses(
                step,
                &kernel.pointers,
                kernel.zero_before.map(|b| b.pointer),
                self.pointwise_inputs.get(&step).copied(),
            )
        });
        // Prospective LN reads are reserved at their ORIGINAL target kernel
        // positions before any prefix can recycle an early-dead saved buffer.
        let prospective = self
            .layer_norm_preparation
            .as_ref()
            .map(|p| p.prospective_uses())
            .unwrap_or_default();
        let attention_uses = self
            .attention_training_preparation
            .as_ref()
            .map(|p| p.prospective_uses(&self.kernels))
            .unwrap_or_default();
        let online_uses = self
            .online_attention_pair_preparation
            .as_ref()
            .map(|p| p.prospective_uses(&self.kernels))
            .unwrap_or_default();
        let (slots, remap) = plan_slots_profiled(
            &allocations,
            uses.chain(
                prospective
                    .into_iter()
                    .chain(attention_uses)
                    .chain(online_uses)
                    .map(|(step, p)| (step.saturating_mul(2).saturating_add(1), p)),
            ),
            end,
            &mut self.info.reuse,
        )?;
        if let Some(preparation) = &mut self.attention_training_preparation {
            preparation.remap(&remap);
        }

        if let Some(preparation) = &mut self.layer_norm_preparation {
            preparation.remap(&remap);
        }
        if let Some(preparation) = &mut self.online_attention_pair_preparation {
            preparation.remap(&remap);
        }
        self.info.reused_allocations += allocations.len() - slots.len();
        let old_sources: Vec<_> = self
            .sources
            .iter()
            .filter_map(|(&node, &storage)| match storage {
                SourceStorage::Owned(index) => Some((node, allocations[index].id)),
                SourceStorage::External => None,
            })
            .collect();
        let mut buffers: Vec<_> = std::mem::take(&mut self.buffers)
            .into_iter()
            .map(Some)
            .collect();
        for slot in slots {
            self.buffers.push(
                buffers[slot.original]
                    .take()
                    .context("memory slot owner reused")?,
            );
        }
        let source_slots: HashMap<_, _> = self
            .buffers
            .iter()
            .enumerate()
            .map(|(i, b)| (binding(b, &self.stream).pointer, i))
            .collect();
        for (node, pointer) in old_sources {
            self.sources.insert(
                node,
                SourceStorage::Owned(
                    *source_slots
                        .get(&remap[&pointer])
                        .context("source slot missing")?,
                ),
            );
        }
        for b in self.fp8_saved.values_mut() {
            b.pointer = *remap
                .get(&b.pointer)
                .context("FP8 temporary lost during reuse")?;
        }
        for kernel in &mut self.kernels {
            for pointer in &mut kernel.pointers {
                if let Some(&replacement) = remap.get(pointer) {
                    *pointer = replacement;
                }
            }
            if let Some(b) = &mut kernel.zero_before {
                b.pointer = *remap.get(&b.pointer).unwrap_or(&b.pointer);
            }
        }
        self.values
            .retain(|node, _| retained.contains(node) || future.contains(node));
        for value in self.values.values_mut() {
            value.binding.pointer = *remap
                .get(&value.binding.pointer)
                .unwrap_or(&value.binding.pointer);
        }
        let allocated_bytes = self
            .info
            .f32_bytes
            .checked_add(self.info.bf16_bytes)
            .context("mixed allocation byte count overflow")?;
        let newly_allocated = allocated_bytes
            .checked_sub(previous_retained_bytes)
            .context("mixed retained allocation accounting decreased")?;
        self.info.unpooled_bytes = self
            .info
            .unpooled_bytes
            .checked_add(newly_allocated)
            .context("mixed unpooled byte count overflow")?;
        self.info.f32_bytes = 0;
        self.info.bf16_bytes = 0;
        for buffer in &self.buffers {
            let b = binding(buffer, &self.stream);
            match b.dtype {
                DType::F32 => self.info.f32_bytes += b.len * 4,
                DType::BF16 => self.info.bf16_bytes += b.len * 2,
                _ => unreachable!(),
            }
        }
        // Original alloc_zeros may still be queued. Fence before dropping any
        // discarded owner; the remapped program has not launched or captured.
        self.stream.synchronize()?;
        Ok(self.info.f32_bytes + self.info.bf16_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tnsr_training::memory::plan_slots;

    #[test]
    fn pointwise_handoff_requires_dead_inputs_and_distinct_output_storage() -> Result<()> {
        let args = [1, 2, 3, 4, 5];
        let buffers = args.map(|id| Allocation {
            id,
            dtype: DType::BF16,
            elements: 16_384 * 3_072,
            pinned: false,
            future_live: id >= 4,
        });
        let uses = |split, zero| kernel_uses(0, &args, zero, split);
        let (slots, map) = plan_slots(&buffers, uses(Some(3), None), 2)?;
        assert_eq!(slots.len(), 3);
        assert_ne!(map[&4], map[&5]);
        // Only one of the three inputs truly dies at this launch.
        let mut retained = buffers;
        retained[0].pinned = true;
        retained[1].future_live = true;
        let (slots, map) = plan_slots(&retained, uses(Some(3), None), 2)?;
        assert_eq!(slots.len(), 4);
        assert_eq!(map[&4], 3);
        assert_ne!(map[&4], map[&5]);
        // Subsequent reads, including prospective rewrite reads, still win.
        let later = [(1, 1), (2, 2), (2, 3)];
        let (slots, _) = plan_slots(&buffers, uses(Some(3), None).chain(later), 4)?;
        assert_eq!(slots.len(), 5);
        for ordinary in [uses(None, None), uses(Some(3), Some(4))] {
            assert_eq!(plan_slots(&buffers, ordinary, 2)?.0.len(), 5);
        }
        Ok(())
    }
}
