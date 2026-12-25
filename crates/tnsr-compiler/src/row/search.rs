//! Bounded search over row schedules. Ranking is independent of legality.
use super::{RowKernel, RowOp, schedule};
use crate::registers::{self, RegisterPressure};
use crate::tensor::ReduceOp;
use crate::tile::{DType, Stmt, TileIR, row_tree::RowTree};
use anyhow::{Result, ensure};

/// Keep the caller's accumulation and output storage contract for every trial.
#[derive(Clone, Copy, Debug)]
pub enum RowMode<'a> {
    Ordered,
    Streamed(&'a [DType]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scratch {
    /// The existing lowering, including its original barriers.
    Original,
    /// One tree buffer. Fence each broadcast that precedes another tree.
    Reuse,
    /// Rotate two buffers. The intervening tree already has a uniform barrier.
    Alternate,
}

/// Limits for one block per row. These do not certify JIT register usage.
#[derive(Clone, Copy, Debug)]
pub struct RowSearch {
    pub max_threads: usize,
    pub max_shared_bytes: usize,
    pub max_items_per_lane: usize,
    /// Changing lane count changes the grouping of floating point additions.
    pub allow_tree_change: bool,
}

impl Default for RowSearch {
    fn default() -> Self {
        Self {
            max_threads: 1024,
            max_shared_bytes: 48 * 1024,
            max_items_per_lane: 32,
            allow_tree_change: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowFeatures {
    pub lanes: usize,
    pub items_per_lane: usize,
    pub scratch: Scratch,
    pub shared_bytes: usize,
    pub barriers: usize,
    pub registers: RegisterPressure,
}

pub struct RowCandidate {
    pub features: RowFeatures,
    pub ir: TileIR,
}

impl RowKernel<'_> {
    /// Return legal candidates in ascending cost order. Score each candidate
    /// once. Ties prefer the existing kernel if it fits the supplied limits.
    /// Callers must launch with the selected lane count, even for Original.
    pub fn discover<K: Ord>(
        &self,
        mode: RowMode<'_>,
        limits: RowSearch,
        mut cost: impl FnMut(&RowFeatures) -> K,
    ) -> Result<Vec<RowCandidate>> {
        RowTree::new(self.lanes)?;
        ensure!(
            self.width > 0 && self.width.is_multiple_of(self.lanes),
            "invalid baseline row geometry"
        );
        let outputs: Vec<_> = self.outputs.iter().map(|o| o.1).collect();
        let stages = schedule(self.ops, &outputs)?;
        let reductions = stages.len() - 1;
        ensure!(reductions > 0, "schedule discovery needs a row reduction");
        let has_max = stages
            .iter()
            .filter_map(|s| s.reduction)
            .any(|i| matches!(self.ops[i], RowOp::Reduce(ReduceOp::Max, _)));
        let ordered = matches!(mode, RowMode::Ordered);
        let alternatives = [32, 64, 128, 256, 512, 1024]
            .into_iter()
            .filter(|&n| limits.allow_tree_change && n != self.lanes);
        let mut candidates = vec![];
        for lanes in std::iter::once(self.lanes).chain(alternatives) {
            let items_per_lane = self.width / lanes;
            if lanes > limits.max_threads
                || !self.width.is_multiple_of(lanes)
                || items_per_lane > limits.max_items_per_lane
            {
                continue;
            }
            let kernel = Self { lanes, ..*self };
            for scratch in [Scratch::Original, Scratch::Reuse, Scratch::Alternate] {
                // Ordered sums already have dedicated buffers and no trailing fence.
                if (scratch == Scratch::Alternate
                    && (reductions < 2 || (ordered && !has_max && reductions == 2)))
                    || (scratch == Scratch::Reuse && reductions == 1 && ordered && !has_max)
                {
                    continue;
                }
                let ir = kernel.lower_scheduled(mode, scratch)?;
                if ir.shared_mem_bytes > limits.max_shared_bytes {
                    continue;
                }
                let features = RowFeatures {
                    lanes,
                    items_per_lane,
                    scratch,
                    shared_bytes: ir.shared_mem_bytes,
                    registers: registers::estimate(&ir)?,
                    barriers: ir
                        .body
                        .stmts
                        .iter()
                        .filter(|s| matches!(s, Stmt::Barrier))
                        .count(),
                };
                candidates.push((cost(&features), RowCandidate { features, ir }));
            }
        }
        ensure!(
            !candidates.is_empty(),
            "no row schedule fits the supplied limits"
        );
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(candidates
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::{Precision, RowLayout, RowOp};
    use crate::tensor::BinaryOp;

    // Three trees exercise reuse of the first buffer after the second broadcast.
    fn kernel() -> RowKernel<'static> {
        use RowOp::{Binary, Input, Reduce};
        RowKernel {
            name: "rows",
            width: 512,
            lanes: 128,
            ops: &[
                Input {
                    slot: 0,
                    layout: RowLayout::Matrix,
                },
                Reduce(ReduceOp::Sum, 0),
                Binary(BinaryOp::Sub, 0, 1),
                Reduce(ReduceOp::Sum, 2),
                Binary(BinaryOp::Mul, 0, 3),
                Reduce(ReduceOp::Sum, 4),
            ],
            precision: &[Precision::Ordinary; 6],
            inputs: &[("x", DType::F32)],
            outputs: &[("out", 5, RowLayout::Row)],
        }
    }

    #[test]
    fn fixed_tree_ranking_keeps_baseline_on_ties_and_respects_limits() -> Result<()> {
        let kernel = kernel();
        let choices = kernel.discover(RowMode::Ordered, RowSearch::default(), |_| 0)?;
        let geometry: Vec<_> = choices
            .iter()
            .map(|c| {
                let f = c.features;
                assert_eq!(f.lanes, 128);
                (f.scratch, f.shared_bytes, f.barriers)
            })
            .collect();
        assert_eq!(
            geometry,
            [
                (Scratch::Original, 1536, 24),
                (Scratch::Reuse, 512, 26),
                (Scratch::Alternate, 1024, 24)
            ]
        );
        let limits = RowSearch {
            max_shared_bytes: 1024,
            ..RowSearch::default()
        };
        let mut calls = 0;
        let ranked = kernel.discover(RowMode::Ordered, limits, |f| {
            calls += 1;
            f.barriers
        })?;
        assert_eq!(calls, 2);
        assert_eq!(ranked[0].features.scratch, Scratch::Alternate);
        assert_eq!(ranked[1].features.scratch, Scratch::Reuse);
        for unsupported in [
            RowSearch {
                max_shared_bytes: 511,
                ..limits
            },
            RowSearch {
                max_threads: 64,
                ..limits
            },
            RowSearch {
                max_items_per_lane: 3,
                ..limits
            },
        ] {
            assert!(
                kernel
                    .discover(RowMode::Ordered, unsupported, |_| 0)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn changed_tree_requires_opt_in_and_full_lane_groups() -> Result<()> {
        let kernel = RowKernel {
            width: 384,
            ..kernel()
        };
        let limits = RowSearch {
            allow_tree_change: true,
            max_items_per_lane: 6,
            ..RowSearch::default()
        };
        let choices = kernel.discover(RowMode::Ordered, limits, |f| f.lanes)?;
        assert_eq!(
            choices.iter().map(|c| c.features.lanes).collect::<Vec<_>>(),
            [64, 64, 64, 128, 128, 128]
        );
        assert!(
            kernel
                .discover(RowMode::Streamed(&[]), limits, |_| 0)
                .is_err()
        );
        let invalid = RowKernel { lanes: 0, ..kernel };
        assert!(invalid.discover(RowMode::Ordered, limits, |_| 0).is_err());
        Ok(())
    }
}
