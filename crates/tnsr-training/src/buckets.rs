//! Plan finite sequence shapes without changing the order of optimizer inputs.
//!
//! Each input length represents one independent attention sequence, even if
//! several documents share a storage row. Call this once per optimizer update
//! to keep the same examples and loss normalization across bucket choices.

use anyhow::{Context, Result, ensure};
use std::ops::Range;

/// Allowed sequence widths, in strictly increasing order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceBuckets {
    lengths: Vec<usize>,
}

/// A contiguous group of independent sequences with one common execution shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketBatch {
    /// Indices into the input lengths, one real segment per batch lane.
    pub segments: Range<usize>,
    /// The execution width for every lane in this microbatch.
    pub sequence: usize,
    /// Occupied input positions, including any unsupervised prompt tokens.
    pub valid_positions: usize,
    /// Padding across all lanes, including unused lanes in the final microbatch.
    pub padded_positions: usize,
}

impl SequenceBuckets {
    /// Construct a nonempty set of positive widths. The caller chooses any
    /// alignment required by the backend or the model.
    pub fn new(lengths: &[usize]) -> Result<Self> {
        ensure!(
            !lengths.is_empty() && lengths[0] > 0 && lengths.windows(2).all(|p| p[0] < p[1]),
            "sequence buckets must be nonempty, positive and strictly increasing"
        );
        Ok(Self {
            lengths: lengths.to_vec(),
        })
    }

    /// All widths for which an executor may be needed.
    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// Find the shortest width that can hold the full sequence.
    pub fn select(&self, required: usize) -> Result<usize> {
        ensure!(required > 0, "empty sequence");
        let index = self.lengths.partition_point(|&width| width < required);
        self.lengths
            .get(index)
            .copied()
            .with_context(|| format!("no sequence bucket can fit {required} positions"))
    }

    /// Group segments in input order. Give each segment its own lane with
    /// positions starting at zero, and mask out padding and unused lanes.
    /// Empty input produces no batches. Zero-length segments are invalid.
    pub fn plan(&self, lengths: &[usize], microbatch_rows: usize) -> Result<Vec<BucketBatch>> {
        ensure!(
            microbatch_rows > 0,
            "microbatch must have at least one lane"
        );
        let mut batches = Vec::with_capacity(lengths.len().div_ceil(microbatch_rows));
        let mut start = 0;
        for group in lengths.chunks(microbatch_rows) {
            let end = start + group.len();
            ensure!(!group.contains(&0), "empty segment in range {start}..{end}");
            let sequence = self.select(group.iter().copied().max().context("empty microbatch")?)?;
            let capacity = sequence
                .checked_mul(microbatch_rows)
                .context("microbatch position count overflow")?;
            // Each length is bounded by sequence, so capacity bounds this sum.
            let valid_positions = group.iter().sum();
            batches.push(BucketBatch {
                segments: start..end,
                sequence,
                valid_positions,
                padded_positions: capacity - valid_positions,
            });
            start = end;
        }
        Ok(batches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_smallest_width_at_boundaries() -> Result<()> {
        let buckets = SequenceBuckets::new(&[256, 512, 768, 1024])?;
        assert_eq!(buckets.lengths(), &[256, 512, 768, 1024]);
        for (required, expected) in [(1, 256), (256, 256), (257, 512), (700, 768), (1024, 1024)] {
            assert_eq!(buckets.select(required)?, expected);
        }
        assert!(buckets.select(0).is_err());
        assert!(buckets.select(1025).is_err());
        Ok(())
    }

    #[test]
    fn keeps_input_order_and_accounts_for_incomplete_final_batch() -> Result<()> {
        let buckets = SequenceBuckets::new(&[4, 8, 16])?;
        let plan = buckets.plan(&[5, 3, 1, 2, 9], 2)?;
        assert_eq!(
            plan,
            [
                BucketBatch {
                    segments: 0..2,
                    sequence: 8,
                    valid_positions: 8,
                    padded_positions: 8
                },
                BucketBatch {
                    segments: 2..4,
                    sequence: 4,
                    valid_positions: 3,
                    padded_positions: 5
                },
                BucketBatch {
                    segments: 4..5,
                    sequence: 16,
                    valid_positions: 9,
                    padded_positions: 23
                },
            ]
        );
        assert!(buckets.plan(&[], 2)?.is_empty());
        Ok(())
    }

    #[test]
    fn rejects_invalid_shapes_without_truncation() -> Result<()> {
        for lengths in [&[][..], &[0], &[0, 3], &[5, 4], &[5, 5]] {
            assert!(SequenceBuckets::new(lengths).is_err());
        }
        let buckets = SequenceBuckets::new(&[8])?;
        assert!(buckets.plan(&[5], 0).is_err());
        assert!(buckets.plan(&[5, 0], 2).is_err());
        assert!(buckets.plan(&[5, 6, 9], 2).is_err());
        let huge = SequenceBuckets::new(&[usize::MAX])?;
        assert!(huge.plan(&[1], 2).is_err());
        Ok(())
    }
}
