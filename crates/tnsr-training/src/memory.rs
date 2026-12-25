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
        // Same-kernel inputs and outputs overlap. The physical lifetime is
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
