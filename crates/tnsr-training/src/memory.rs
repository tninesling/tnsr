//! Pure physical-slot planning, shared by final and prefix compaction.
mod budget;
pub use budget::{
    LiveTensor, MemoryBudget, TrainingFootprint, logical_peak_bytes, scheduled_peak_bytes,
};
mod profile;
use anyhow::{Result, ensure};
pub use profile::ReuseProfile;
use std::collections::HashMap;
pub use tnsr_tile::tile::DType;

/// Logical storage. IDs are opaque and never dereferenced by the planner.
#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    pub id: u64,
    pub elements: usize,
    pub dtype: DType,
    pub pinned: bool,
    pub future_live: bool,
}
/// Index of the original allocation that backs a physical slot.
#[derive(Debug)]
pub struct Slot {
    pub original: usize,
    allocation: Allocation,
    last: usize,
}

/// Reuse equal-dtype buffers only across disjoint lifetimes within a prefix.
/// Each use is a zero-based step and a storage ID. IDs outside the allocation
/// list are external bindings and never remapped.
pub fn plan_slots(
    allocations: &[Allocation],
    uses: impl IntoIterator<Item = (usize, u64)>,
    end: usize,
) -> Result<(Vec<Slot>, HashMap<u64, u64>)> {
    plan_slots_profiled(allocations, uses, end, &mut ReuseProfile::default())
}

/// Plan the same slots, accumulating storage diagnostics across prefixes.
pub fn plan_slots_profiled(
    allocations: &[Allocation],
    uses: impl IntoIterator<Item = (usize, u64)>,
    end: usize,
    profile: &mut ReuseProfile,
) -> Result<(Vec<Slot>, HashMap<u64, u64>)> {
    let mut indices = HashMap::new();
    for (index, a) in allocations.iter().enumerate() {
        ensure!(
            indices.insert(a.id, index).is_none(),
            "duplicate mixed allocation ID"
        );
    }
    let mut ranges = vec![(end, 0); allocations.len()];
    for (step, pointer) in uses {
        ensure!(step < end, "mixed allocation use outside prefix");
        if let Some(&index) = indices.get(&pointer) {
            ranges[index].0 = ranges[index].0.min(step);
            ranges[index].1 = ranges[index].1.max(step);
        }
    }
    for (a, range) in allocations.iter().zip(&mut ranges) {
        if a.pinned {
            *range = (0, end);
        } else if a.future_live {
            // The value is needed beyond this prefix. Its actual birth may
            // still follow another allocation's death, permitting safe reuse.
            range.1 = end;
        }
    }
    let mut order: Vec<_> = (0..allocations.len()).collect();
    order.sort_by_key(|&i| ranges[i].0);
    profile.record(allocations, &ranges, &order)?;
    let mut slots: Vec<Slot> = Vec::new();
    let mut remap = HashMap::new();
    for index in order {
        let a = &allocations[index];
        let (first, last) = ranges[index];
        // A future alias monopolizes its whole slot across prefix passes.
        // Keep it in its power-of-two size class (group tiny values up to
        // 256 B). This leaves large activation slots free for subsequent
        // layers. Once both lifetimes are known, compact without a size cap.
        let max_elements = if a.future_live {
            a.elements
                .checked_next_power_of_two()
                .unwrap_or(usize::MAX)
                .max(256 / a.dtype.size_bytes())
        } else {
            usize::MAX
        };
        // Same-step inputs and outputs overlap. The physical lifetime is
        // convex across prior aliases; this may forgo reuse but cannot shorten it.
        let available = if a.pinned {
            None
        } else {
            slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    !s.allocation.pinned
                        && s.last < first
                        && s.allocation.dtype == a.dtype
                        && s.allocation.elements >= a.elements
                        && s.allocation.elements <= max_elements
                })
                .min_by_key(|(_, s)| s.allocation.elements)
                .map(|(i, _)| i)
        };
        let slot = if let Some(i) = available {
            slots[i].last = last;
            i
        } else {
            slots.push(Slot {
                original: index,
                allocation: *a,
                last,
            });
            slots.len() - 1
        };
        remap.insert(a.id, slots[slot].allocation.id);
    }
    Ok((slots, remap))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn future_reuse_obeys_size_class_edges() -> Result<()> {
        for (requested, capacity, expected_slots) in [
            (1, 64, 1), // Tiny allocations share the first 256 B.
            (1, 65, 2),
            (1_024, 1_024, 1),
            (1_024, 1_025, 2),
            (1_025, 2_048, 1),
            (1_025, 2_049, 2),
        ] {
            let a = [
                allocation(1, capacity, DType::F32, false, false),
                allocation(2, requested, DType::F32, false, true),
            ];
            let (slots, _) = plan_slots(&a, [(0, 1), (1, 2)], 2)?;
            assert_eq!(slots.len(), expected_slots);
        }
        Ok(())
    }

    #[test]
    fn small_future_values_do_not_monopolize_large_activation_slots() -> Result<()> {
        // Each layer leaves a cast weight alive for backward, but only needs
        // the large scratch buffer for its own forward. Simulate repeated
        // prefix compactions with the remapped uses from all prior layers.
        let mut buffers = Vec::new();
        let mut uses = Vec::new();
        for layer in 0..18_usize {
            let tmp = u64::try_from(2 * layer)?;
            let weight = tmp + 1;
            buffers.push(allocation(tmp, 16_384 * 3_072, DType::BF16, false, false));
            buffers.push(allocation(weight, 1_024 * 3_072, DType::BF16, false, true));
            uses.extend([(2 * layer, tmp), (2 * layer + 1, weight)]);
            let (slots, remap) = plan_slots(&buffers, uses.iter().copied(), 2 * layer + 2)?;
            for (_, pointer) in &mut uses {
                *pointer = remap[pointer];
            }
            buffers = slots.iter().map(|s| buffers[s.original]).collect();
            assert_eq!(remap[&tmp], 0);
            assert_eq!(remap[&weight], weight);
            assert_eq!(buffers.len(), layer + 2);
        }
        Ok(())
    }

    #[test]
    fn dead_values_can_still_use_oversized_buffers() -> Result<()> {
        let a = [
            allocation(1, 1 << 20, DType::F32, false, false),
            allocation(2, 1, DType::F32, false, false),
        ];
        let (slots, map) = plan_slots(&a, [(0, 1), (1, 2)], 2)?;
        assert_eq!(slots.len(), 1);
        assert_eq!(map[&2], 1);
        Ok(())
    }
    fn allocation(
        pointer: u64,
        len: usize,
        dtype: DType,
        pinned: bool,
        future_live: bool,
    ) -> Allocation {
        Allocation {
            id: pointer,
            elements: len,
            dtype,
            pinned,
            future_live,
        }
    }
    #[test]
    fn profile_counts_overlaps_and_reused_storage_once() -> Result<()> {
        let a = [
            allocation(1, 32, DType::F32, false, false),
            allocation(2, 16, DType::BF16, false, true),
            allocation(3, 16, DType::F32, true, true),
            allocation(4, 12, DType::F32, false, true),
            allocation(5, 16, DType::F32, false, false),
        ];
        let mut profile = ReuseProfile::default();
        let uses = [(0, 1), (1, 1), (1, 2), (1, 2), (2, 4), (2, 999)];
        let (_, map) = plan_slots_profiled(&a, uses, 3, &mut profile)?;
        assert_eq!(map[&4], 1);
        // The unused buffer is allocated but not live. The pinned future
        // value counts only as pinned. Duplicate and external reads are free.
        assert_eq!(profile.peak_allocated_bytes, 336);
        assert_eq!(profile.peak_live_bytes, 224);
        assert_eq!(profile.peak_pinned_bytes, 64);
        assert_eq!(profile.peak_future_bytes, 80);
        assert_eq!(profile.peak_future_bf16_bytes, 32);
        assert_eq!(profile.peak_future_f32_bytes, 48);
        let before = profile.clone();
        plan_slots_profiled(&a[3..4], [], 0, &mut profile)?;
        assert_eq!(profile, before);
        Ok(())
    }

    #[test]
    fn profile_rejects_overflow_and_ignores_external_bindings() -> Result<()> {
        let mut profile = ReuseProfile::default();
        let a = allocation(1, usize::MAX, DType::F32, false, false);
        assert!(plan_slots_profiled(&[a], [], 1, &mut profile).is_err());
        plan_slots_profiled(&[], [(usize::MAX - 1, 9)], usize::MAX, &mut profile)?;
        assert_eq!(profile, ReuseProfile::default());
        Ok(())
    }

    #[test]
    fn prefix_future_live_keeps_actual_birth_and_blocks_later_overwrite() {
        let a = [
            allocation(1, 32, DType::F32, false, false),
            allocation(2, 16, DType::F32, false, true),
            allocation(3, 16, DType::F32, false, false),
        ];
        let (slots, map) = plan_slots(&a, [(0, 1), (1, 1), (2, 2), (3, 3)], 4).unwrap();
        assert_eq!(slots.len(), 2);
        assert_eq!(map[&2], 1); // Future-live value reuses storage before its birth.
        assert_ne!(map[&3], 1); // Its future alias must survive subsequent writes.
    }
    #[test]
    fn physical_convex_spans_same_step_pinning_dtype_and_capacity_are_respected() {
        let a = [
            allocation(1, 32, DType::F32, false, false),
            allocation(2, 16, DType::F32, false, false),
            allocation(3, 32, DType::BF16, false, false),
            allocation(4, 64, DType::F32, false, false),
            allocation(5, 16, DType::F32, true, false),
        ];
        let (_, map) = plan_slots(
            &a,
            [(0, 1), (4, 1), (2, 2), (5, 2), (6, 3), (7, 4), (8, 5)],
            9,
        )
        .unwrap();
        assert_ne!(map[&1], map[&2]); // A physical slot's disconnected uses remain convex.
        assert_ne!(map[&2], map[&3]);
        assert_eq!(map[&4], 4); // No smaller slot can hold it.
        assert_eq!(map[&5], 5); // True source/sink is pinned from execution start.
        let (_, same) = plan_slots(&a[..2], [(0, 1), (1, 1), (1, 2)], 2).unwrap();
        assert_ne!(same[&1], same[&2]);
    }
    #[test]
    fn zero_before_is_a_use_and_repeated_prefix_remap_is_safe() {
        let a = [
            allocation(1, 32, DType::F32, false, false),
            allocation(2, 16, DType::F32, false, true),
        ];
        // The first use of 2 is scatter zeroing, prior to its later scatter.
        let (_, map) = plan_slots(&a, [(0, 1), (1, 2), (2, 2)], 3).unwrap();
        assert_eq!(map[&2], 1);
        let next = [
            allocation(1, 32, DType::F32, false, true),
            allocation(3, 16, DType::F32, false, false),
        ];
        let (_, map) = plan_slots(&next, [(0, 1), (1, 1), (2, 1), (3, 3)], 4).unwrap();
        assert_eq!(map[&1], 1);
        assert_eq!(map[&3], 3);
    }
    #[test]
    fn generated_intervals_never_share_overlapping_or_mismatched_slots() {
        for seed in 0..32_usize {
            let end = 25;
            let mut uses = Vec::new();
            let mut spans = Vec::new();
            let mut allocations = Vec::new();
            for index in 0..40_usize {
                let first = (index * 7 + seed * 3) % 19;
                let last = first + (index + seed) % 6;
                let pinned = index % 11 == 0;
                let live = index % 5 == 0;
                let pointer = u64::try_from(index + 1).unwrap();
                allocations.push(allocation(
                    pointer,
                    8 << (index % 4),
                    if index % 3 == 0 {
                        DType::BF16
                    } else {
                        DType::F32
                    },
                    pinned,
                    live,
                ));
                uses.extend([(first, pointer), (last, pointer)]);
                spans.push(if pinned {
                    (0, end)
                } else {
                    (first, if live { end } else { last })
                });
            }
            let (_, map) = plan_slots(&allocations, uses, end).unwrap();
            for (i, a) in allocations.iter().enumerate() {
                let owner = &allocations[usize::try_from(map[&a.id] - 1).unwrap()];
                assert_eq!(owner.dtype, a.dtype);
                assert!(owner.elements >= a.elements);
                if a.pinned {
                    assert_eq!(map[&a.id], a.id);
                }
                for (j, b) in allocations[..i].iter().enumerate() {
                    if map[&a.id] == map[&b.id] {
                        assert!(spans[i].1 < spans[j].0 || spans[j].1 < spans[i].0);
                        assert!(!a.pinned && !b.pinned);
                    }
                }
            }
        }
    }
}
