//! Peaks observed while compacting physical execution prefixes. Previous
//! aliases are a single allocation with a convex lifetime. These numbers
//! therefore describe the planner's constraints, not ideal logical liveness.
use super::{Allocation, DType};
use anyhow::{Context, Result};
use std::{cmp::Reverse, collections::BinaryHeap};

/// Independent high-water marks in bytes across compaction calls. Count only
/// owned tensor allocations. Exclude external weights, optimizer state, CUDA
/// allocator rounding, and any other allocations outside the reuse pass.
/// Zero when reuse is disabled.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct ReuseProfile {
    /// Bytes entering a single pass before that pass aliases any buffers.
    pub peak_allocated_bytes: usize,
    /// Overlap of inclusive use ranges, counting pinned and future-live values.
    pub peak_live_bytes: usize,
    /// Storage kept for a whole execution (e.g. sources and returned gradients).
    pub peak_pinned_bytes: usize,
    /// Non-pinned values needed beyond the current completed prefix.
    pub peak_future_bytes: usize,
    /// F32 part at the first peak of total future storage.
    pub peak_future_f32_bytes: usize,
    /// BF16 part at that same peak.
    pub peak_future_bf16_bytes: usize,
}

impl ReuseProfile {
    pub(super) fn record(
        &mut self,
        allocations: &[Allocation],
        ranges: &[(usize, usize)],
        order: &[usize],
    ) -> Result<()> {
        let mut allocated = 0usize;
        let (mut pinned, mut future, mut f32, mut bf16) = (0, 0, 0, 0);
        let (mut live, mut peak) = (0, 0);
        // Birth order is already available from the allocator. Do not size a
        // timeline by the kernel index, which may be large for sparse traces.
        let mut dying = BinaryHeap::new();
        for &index in order {
            let a = allocations[index];
            let bytes = a
                .elements
                .checked_mul(a.dtype.size_bytes())
                .context("mixed allocation size overflow")?;
            allocated = allocated
                .checked_add(bytes)
                .context("mixed payload overflow")?;
            // Subtotals fit because allocated is checked on each iteration.
            if a.pinned {
                pinned += bytes;
            } else if a.future_live {
                future += bytes;
                match a.dtype {
                    DType::F32 => f32 += bytes,
                    DType::BF16 => bf16 += bytes,
                    _ => {}
                }
            }
            let (first, last) = ranges[index];
            if first > last {
                continue;
            }
            // Outputs coexist with inputs in their last consuming kernel.
            while dying.peek().is_some_and(|&Reverse((end, _))| end < first) {
                let Reverse((_, released)) = dying.pop().context("missing live interval")?;
                live -= released;
            }
            live += bytes;
            peak = peak.max(live);
            dying.push(Reverse((last, bytes)));
        }
        self.peak_allocated_bytes = self.peak_allocated_bytes.max(allocated);
        self.peak_live_bytes = self.peak_live_bytes.max(peak);
        self.peak_pinned_bytes = self.peak_pinned_bytes.max(pinned);
        if future > self.peak_future_bytes {
            self.peak_future_bytes = future;
            self.peak_future_f32_bytes = f32;
            self.peak_future_bf16_bytes = bf16;
        }
        Ok(())
    }
}
