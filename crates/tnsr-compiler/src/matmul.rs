//! Rank legal schedules for a planned GEMM. This path does not select runtime kernels.
pub mod producers;
use crate::{
    registers::{self, RegisterPressure},
    tile::{MatMulRegion, MatMulResources, MatMulSchedule, TileGraph, TileIR},
    traffic::{self, MatMulTraffic},
};
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug, Default)]
pub struct MatMulSearch {
    pub resources: MatMulResources,
    pub supports_async: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatMulFeatures {
    pub schedule: MatMulSchedule,
    pub registers: RegisterPressure,
    pub traffic: MatMulTraffic,
}

pub struct MatMulCandidate {
    pub features: MatMulFeatures,
    /// Standalone region zero. Compile candidates separately.
    pub ir: TileIR,
}

impl MatMulSearch {
    /// Preserve arithmetic and physical input maps. Score each admitted schedule
    /// once, lowest first. Stable ties favor the incumbent when it fits.
    pub fn discover<K: Ord>(
        &self,
        region: &MatMulRegion,
        mut cost: impl FnMut(&MatMulFeatures) -> K,
    ) -> Result<Vec<MatMulCandidate>> {
        let schedules = region.schedule_candidates(self.resources, self.supports_async)?;
        ensure!(
            !schedules.is_empty(),
            "no matrix schedule fits the supplied limits"
        );
        let mut candidates = Vec::with_capacity(schedules.len());
        let mut trial = region.clone();
        for schedule in schedules {
            trial.schedule = schedule;
            let traffic = traffic::estimate(&trial)?;
            let mut ir = TileGraph::lower_matmul_region(&trial, 0)?;
            ir.optimize_indices()?;
            let registers = registers::estimate(&ir)?;
            let features = MatMulFeatures {
                schedule,
                registers,
                traffic,
            };
            candidates.push((cost(&features), MatMulCandidate { features, ir }));
        }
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
    use crate::{DType, MatMulCapabilities, MatMulPrecision};
    use tnsr_core::{graph::TensorGraph, tensor::TensorExpr};

    #[test]
    fn rank_once_per_lowering_and_preserve_the_plan() -> Result<()> {
        let mut graph = TensorGraph::<half::bf16>::new();
        let a = TensorExpr::input("a", vec![2048, 64]);
        let b = TensorExpr::input("b", vec![64, 256]);
        let mm = graph.add_expr(&a.matmul(b), false);
        let mut region = MatMulRegion::from_graph(&graph, mm, vec![], vec![mm])?;
        region.schedule = MatMulSchedule::select_for_dtype(
            2048,
            256,
            64,
            DType::BF16,
            MatMulCapabilities {
                tf32: false,
                f16: false,
                bf16: true,
            },
            MatMulPrecision::NativeHalf,
        );
        let original = region.clone();
        let mut search = MatMulSearch::default();
        let mut calls = 0;
        let tied = search.discover(&region, |_| {
            calls += 1;
            0
        })?;
        assert_eq!(calls, tied.len());
        assert!(calls > 1);
        assert_eq!(tied[0].features.schedule, original.schedule);
        for c in &tied {
            let f = c.features;
            assert_eq!(c.ir.shared_mem_bytes, f.schedule.shared_mem_bytes());
            assert!(f.registers.peak_words > 0);
            assert_eq!(f.traffic.output_store_bytes, 2048 * 256 * 2);
            assert_eq!(f.schedule.pipeline_stages, 1);
        }
        let ranked = search.discover(&region, |f| f.registers.peak_words)?;
        let words: Vec<_> = ranked
            .iter()
            .map(|c| c.features.registers.peak_words)
            .collect();
        assert!(words.is_sorted());
        assert!(words.first() < words.last());
        assert_eq!(region, original);
        search.resources.shared_bytes_per_block = 0;
        assert!(search.discover(&region, |_| unreachable!()).is_err());
        Ok(())
    }
}
