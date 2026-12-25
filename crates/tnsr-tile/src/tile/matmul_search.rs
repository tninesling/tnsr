//! Schedule enumeration for ordinary full-tile GEMMs. No target probing or dispatch.
use anyhow::{Context, Result, ensure};

use super::{
    DType, MatMulAccumulatorExchange, MatMulAccumulatorLayout, MatMulFragmentLoad, MatMulPipeline,
    MatMulPlan, MatMulRegion, MatMulResources, MatMulSchedule, MatMulSharedLayout, MatMulTile,
};

impl MatMulRegion {
    /// Enumerate distinct physical schedules in stable order, with the incumbent
    /// first if admitted. The caller selects arithmetic and target capabilities
    /// before search. No split-K, reordering of K, or input-map changes.
    ///
    /// At most nine geometries × three layouts × two staging policies. An empty
    /// result means no candidate met the conservative two-block resource budget.
    pub fn schedule_candidates(
        &self,
        resources: MatMulResources,
        supports_async: bool,
    ) -> Result<Vec<MatMulSchedule>> {
        let base = self.schedule;
        let MatMulTile { m, n, k } = base.logical_shape;
        ensure!(
            (m, n, k) == (self.m, self.n, self.k)
                && self.lhs_shape.ends_with(&[m, k])
                && self.rhs_shape.ends_with(&[k, n])
                && self.output_shape.strip_suffix(&[m, n]) == Some(self.batch_shape.as_slice())
                && [&self.lhs_shape, &self.rhs_shape, &self.output_shape]
                    .iter()
                    .all(|shape| shape
                        .iter()
                        .try_fold(1usize, |a, &b| a.checked_mul(b))
                        .is_some_and(|size| size > 0 && i64::try_from(size).is_ok())),
            "matrix schedule and region shapes disagree"
        );
        ensure!(
            base.accumulator_exchange == MatMulAccumulatorExchange::FullTile
                && base.fragment_load == MatMulFragmentLoad::PreloadAll,
            "schedule search requires ordinary full-tile GEMM"
        );
        MatMulSchedule::validate_grid_group_m(base.grid_group_m)?;
        ensure!(
            base.valid_search_geometry(),
            "unsupported baseline GEMM geometry"
        );
        let mut allow_async = supports_async;
        for (value, shape) in [
            (self.lhs_value, &self.lhs_shape),
            (self.rhs_value, &self.rhs_shape),
        ] {
            let input = self
                .inputs
                .iter()
                .find(|input| input.value == value)
                .context("matrix operand missing from region inputs")?;
            ensure!(
                &input.tensor.shape == shape
                    && input.tensor.dtype == base.storage_dtype
                    && input.tensor.access.results.len() == input.source_shape.len(),
                "matrix operand shape or dtype disagrees with the schedule"
            );
            allow_async &= input.tensor.predicate.is_none() && input.tensor.out_of_bounds.is_none();
        }

        let mut candidates = Vec::new();
        for geometry in base.search_geometries(resources) {
            for shared in [
                MatMulSharedLayout::Contiguous,
                MatMulSharedLayout::Padded,
                MatMulSharedLayout::Swizzled,
            ] {
                for pipeline in [MatMulPipeline::Synchronous, MatMulPipeline::DoubleBuffered] {
                    if !allow_async && pipeline == MatMulPipeline::DoubleBuffered {
                        continue;
                    }
                    // Re-prove actual source groups for every geometry. The
                    // policy may fall back on tails or under resource pressure.
                    let schedule =
                        self.pipeline_schedule(geometry, shared, pipeline, allow_async, resources)?;
                    if schedule.conservative_two_block_fit(resources)
                        && !candidates.contains(&schedule)
                    {
                        candidates.push(schedule);
                    }
                }
            }
        }
        if let Some(index) = candidates.iter().position(|s| *s == base) {
            candidates[..=index].rotate_right(1);
        }
        Ok(candidates)
    }
}

impl MatMulSchedule {
    // Schedules are public data. Check ownership and instruction sizes before
    // using them in allocation or copy arithmetic, even for the incumbent.
    fn valid_search_geometry(self) -> bool {
        let MatMulTile { m, n, k } = self.block_tile;
        let storage = self.storage_dtype;

        if !matches!(storage, DType::F32 | DType::BF16 | DType::F16) {
            return false;
        }
        if self.plan == MatMulPlan::ScalarF32 {
            return self.operand_dtype == storage
                && self.warp_topology == (8, 1)
                && self.warp_fragments == (1, 1)
                && !self.reuse_shared_memory
                && self.instruction_tile == MatMulTile { m: 1, n: 1, k: 1 }
                && (self.register_thread_tile().is_some()
                    || (self.accumulator_layout == MatMulAccumulatorLayout::ThreadScalar
                        && self.block_threads == (16, 16, 1)
                        && (m, n, k) == (16, 16, 16)));
        }
        let (a, b) = self.warp_topology;
        let (x, y) = self.warp_fragments;
        let (dtype, operand, step) = match self.plan {
            MatMulPlan::TensorCoreBF16 => (DType::BF16, DType::BF16, 16),
            MatMulPlan::TensorCoreF16 => (DType::F16, DType::F16, 16),
            MatMulPlan::TensorCoreTf32 | MatMulPlan::TensorCoreTf32x3 => {
                (DType::F32, DType::TF32, 8)
            }
            MatMulPlan::ScalarF32 => return false,
        };
        (storage, self.operand_dtype) == (dtype, operand)
            && self.instruction_tile
                == MatMulTile {
                    m: 16,
                    n: 16,
                    k: step,
                }
            && self.accumulator_layout == MatMulAccumulatorLayout::WarpFragment
            && matches!(self.block_threads, (16, 16, 1) | (32, 4 | 8, 1))
            && matches!(k, 16 | 32 | 64)
            && [a, b, x, y].iter().all(|v| matches!(v, 1 | 2 | 4 | 8))
            && x <= 4
            && y <= 4
            && a * b <= self.thread_count() / 32
            && (m, n) == (16 * a * x, 16 * b * y)
    }

    fn search_geometries(self, resources: MatMulResources) -> Vec<Self> {
        let mut geometries = vec![self];
        if self.plan == MatMulPlan::ScalarF32 {
            let register = self.with_experimental_register_tile(resources);
            if register != self {
                geometries.push(register);
            }
        }
        if self.plan == MatMulPlan::TensorCoreBF16 && self.storage_dtype == DType::BF16 {
            // M/N tails are predicated. Keep the exact number of 16-wide K
            // instructions, including any zero padding on the last step.
            let shape = self.logical_shape;
            let instructions = |depth| shape.k.div_ceil(depth) * (depth / 16);
            let fits = |m, n, k| {
                shape.m >= m && shape.n >= n && instructions(k) == instructions(self.block_tile.k)
            };
            for (side, k) in [(32, 32), (32, 64), (64, 32)] {
                if fits(side, side, k) {
                    let square = Self {
                        block_tile: MatMulTile {
                            m: side,
                            n: side,
                            k,
                        },
                        block_threads: (32, 8, 1),
                        warp_topology: (2, 2),
                        warp_fragments: (side / 32, side / 32),
                        ..self
                    };
                    if square != self {
                        geometries.push(square);
                    }
                    let eight = square.with_experimental_bf16_eight_compute_warps();
                    if eight != square && eight != self {
                        geometries.push(eight);
                    }
                }
            }
            // Keep the original scratch policy. The rectangle builder
            // defaults to an overlay for its explicit CUDA policy callers.
            for (m, n) in [(32, 64), (64, 32), (64, 128), (128, 64)] {
                if let Some(rect) = self.bf16_rectangle_geometry(m, n)
                    && fits(m, n, rect.block_tile.k)
                {
                    geometries.push(rect.with_shared_memory_reuse(self.reuse_shared_memory));
                }
            }
        }
        geometries
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{TensorGraph, TensorGraphNode};
    use crate::tile::{MatMulCapabilities, MatMulPrecision, TileDType, TileGraph, VirtualTensor};

    fn region<D: TileDType>(
        m: usize,
        n: usize,
        k: usize,
        precision: MatMulPrecision,
    ) -> Result<MatMulRegion> {
        let mut graph = TensorGraph::<D>::new();
        let a = graph.graph.add_node(TensorGraphNode::Input {
            name: "a",
            shape: vec![m, k],
        });
        let b = graph.graph.add_node(TensorGraphNode::Input {
            name: "b",
            shape: vec![k, n],
        });
        let root = graph
            .graph
            .add_node(TensorGraphNode::MatMul { shape: vec![m, n] });
        graph.graph.add_edge(a, root, 0);
        graph.graph.add_edge(b, root, 1);
        let mut region = MatMulRegion::from_graph(&graph, root, vec![], vec![root])?;
        region.schedule = MatMulSchedule::select_for_dtype(
            m,
            n,
            k,
            D::TILE_DTYPE,
            MatMulCapabilities {
                tf32: true,
                f16: true,
                bf16: true,
            },
            precision,
        );
        Ok(region)
    }

    fn check_all(region: &MatMulRegion) -> Result<Vec<MatMulSchedule>> {
        let original = region.clone();
        let resources = MatMulResources::default();
        let schedules = region.schedule_candidates(resources, true)?;
        assert_eq!(schedules.first(), Some(&region.schedule));
        assert_eq!(schedules, region.schedule_candidates(resources, true)?);
        assert!(schedules.len() <= 54);
        assert_eq!(*region, original);
        for (i, &s) in schedules.iter().enumerate() {
            assert!(!schedules[..i].contains(&s));
            assert!(s.conservative_two_block_fit(resources));
            assert_eq!(s.logical_shape, region.schedule.logical_shape);
            assert_eq!(s.storage_dtype, region.schedule.storage_dtype);
            assert_eq!(s.operand_dtype, region.schedule.operand_dtype);
            assert_eq!(s.plan, region.schedule.plan);
            assert_eq!(s.instruction_tile, region.schedule.instruction_tile);
            assert_eq!(s.grid_group_m, region.schedule.grid_group_m);
            if s.plan == MatMulPlan::TensorCoreBF16 {
                assert_eq!(s.reuse_shared_memory, region.schedule.reuse_shared_memory);
                let count = |t: MatMulTile| region.k.div_ceil(t.k) * (t.k / 16);
                assert_eq!(count(s.block_tile), count(region.schedule.block_tile));
            }
            let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
            tiles.add_matmul_regions(&[MatMulRegion {
                schedule: s,
                ..region.clone()
            }])?;
            let ir = &tiles.matmul_region_kernels[0].ir;
            ir.validate_layouts().with_context(|| format!("{s:?}"))?;
            assert_eq!(ir.shared_mem_bytes, s.shared_mem_bytes());
        }
        Ok(schedules)
    }

    #[test]
    fn bf16_projection_geometries_lower() -> Result<()> {
        let mut r = region::<half::bf16>(4096, 768, 256, MatMulPrecision::NativeHalf)?;
        r.schedule = r.pipeline_schedule(
            r.schedule
                .with_shared_memory_reuse(true)
                .with_grid_group_m(4)?,
            MatMulSharedLayout::Padded,
            MatMulPipeline::DoubleBuffered,
            true,
            MatMulResources::default(),
        )?;
        let candidates = check_all(&r)?;
        for (m, n, k) in [(32, 32, 32), (32, 32, 64), (64, 64, 32)] {
            assert!(
                candidates
                    .iter()
                    .any(|s| s.block_tile == MatMulTile { m, n, k }
                        && s.warp_topology == (2, 2)
                        && s.pipeline_stages == 2)
            );
        }
        assert!(
            candidates
                .iter()
                .any(|s| s.block_tile.m == 64 && s.block_tile.n == 64 && s.warp_topology == (2, 4))
        );
        for (m, n, k, fragments) in [
            (32, 64, 64, 1),
            (64, 32, 64, 1),
            (64, 128, 32, 2),
            (128, 64, 32, 2),
        ] {
            let side = 16 * fragments;
            assert!(candidates.iter().any(|s| {
                s.block_tile == MatMulTile { m, n, k }
                    && s.warp_topology == (m / side, n / side)
                    && s.warp_fragments == (fragments, fragments)
                    && s.block_threads == (32, 8, 1)
                    && s.async_operands == (true, true)
            }));
        }
        Ok(())
    }

    #[test]
    fn rectangles_require_coverage_and_exchange_budget() -> Result<()> {
        let narrow = region::<half::bf16>(33, 65, 128, MatMulPrecision::NativeHalf)?;
        let candidates = check_all(&narrow)?;
        assert!(candidates.iter().any(|s| s.block_tile
            == MatMulTile {
                m: 32,
                n: 64,
                k: 64
            }));
        assert!(
            candidates
                .iter()
                .all(|s| s.block_tile.m <= 33 && s.block_tile.n <= 65)
        );

        // The full 128×64 F32 exchange alone consumes the default 32 KiB
        // per resident block. Only overlaying operand storage lets it fit.
        let mut r = region::<half::bf16>(256, 256, 128, MatMulPrecision::NativeHalf)?;
        let large = |s: &MatMulSchedule| s.block_tile.m == 128 || s.block_tile.n == 128;
        assert!(!check_all(&r)?.iter().any(large));
        r.schedule = r.schedule.with_shared_memory_reuse(true);
        assert!(check_all(&r)?.iter().any(large));
        Ok(())
    }

    #[test]
    fn gradient_search_preserves_existing_split_and_interleaved_lhs() -> Result<()> {
        let mut r = region::<half::bf16>(256, 768, 1024, MatMulPrecision::NativeHalf)?;
        // Four independent partial gradients. Their reduction remains outside
        // this region. LHS addresses are taken from the original [4096, 256].
        r.batch_shape = vec![4];
        r.lhs_shape.insert(0, 4);
        r.rhs_shape.insert(0, 4);
        r.output_shape.insert(0, 4);
        let a = &mut r.inputs[0];
        a.source_shape = vec![4096, 256];
        a.tensor = VirtualTensor::identity(a.node, a.source_shape.clone(), DType::BF16)
            .permute(&[1, 0])?
            .reshape(vec![256, 4, 1024])?
            .permute(&[1, 0, 2])?;
        let b = &mut r.inputs[1];
        b.source_shape = vec![4096, 768];
        b.tensor = VirtualTensor::identity(b.node, b.source_shape.clone(), DType::BF16)
            .reshape(r.rhs_shape.clone())?;
        let schedules = check_all(&r)?;
        assert!(schedules.iter().any(|s| s.block_tile
            == MatMulTile {
                m: 32,
                n: 32,
                k: 64
            }
            && s.async_operands == (true, true)
            && s.operand_layouts.0.column_major));
        Ok(())
    }

    #[test]
    fn precision_and_storage_remain_fixed() -> Result<()> {
        for precision in [
            MatMulPrecision::StrictF32,
            MatMulPrecision::AllowTf32,
            MatMulPrecision::Tf32x3,
        ] {
            let r = region::<f32>(1024, 256, 128, precision)?;
            let schedules = check_all(&r)?;
            if precision == MatMulPrecision::StrictF32 {
                assert!(
                    schedules
                        .iter()
                        .any(|s| s.register_thread_tile() == Some((4, 4)))
                );
            }
        }
        check_all(&region::<half::f16>(
            256,
            256,
            128,
            MatMulPrecision::NativeHalf,
        )?)?;
        check_all(&region::<half::bf16>(
            32,
            64,
            256,
            MatMulPrecision::StrictF32,
        )?)?;
        Ok(())
    }

    #[test]
    fn maps_prove_transposed_and_hybrid_copies() -> Result<()> {
        let mut r = region::<half::bf16>(256, 683, 1024, MatMulPrecision::NativeHalf)?;
        let a = &mut r.inputs[0];
        a.source_shape = vec![1024, 256];
        a.tensor = VirtualTensor::identity(a.node, a.source_shape.clone(), DType::BF16)
            .permute(&[1, 0])?;
        let schedules = check_all(&r)?;
        assert!(
            schedules
                .iter()
                .any(|s| s.async_operands == (true, false) && s.operand_layouts.0.column_major)
        );
        assert!(schedules.iter().all(|s| !s.async_operands.1));
        assert!(schedules.iter().any(|s| s.block_tile.k == 64));
        Ok(())
    }

    #[test]
    fn preserve_padded_instruction_count_when_k_has_a_tail() -> Result<()> {
        let r = region::<half::bf16>(4096, 256, 641, MatMulPrecision::NativeHalf)?;
        let candidates = check_all(&r)?;
        assert!(candidates.iter().any(|s| s.block_tile.m == 32));
        assert!(candidates.iter().all(|s| s.block_tile.k == 32));
        Ok(())
    }

    #[test]
    fn target_limits_and_bad_bindings() -> Result<()> {
        let mut r = region::<half::bf16>(256, 768, 1024, MatMulPrecision::NativeHalf)?;
        let resources = MatMulResources::default();
        r.schedule = r.pipeline_schedule(
            r.schedule,
            MatMulSharedLayout::Padded,
            MatMulPipeline::DoubleBuffered,
            true,
            resources,
        )?;
        let sync = r.schedule_candidates(resources, false)?;
        assert!(!sync.is_empty() && sync.iter().all(|s| s.pipeline_stages == 1));
        let tight = MatMulResources {
            shared_bytes_per_block: 8192,
            ..resources
        };
        let schedules = r.schedule_candidates(tight, true)?;
        assert!(!schedules.is_empty() && schedules.iter().all(|s| s.shared_mem_bytes() <= 8192));
        assert!(
            r.schedule_candidates(
                MatMulResources {
                    threads_per_sm: 0,
                    ..resources
                },
                true
            )?
            .is_empty()
        );
        let valid = r.schedule;
        r.schedule.block_tile.m = usize::MAX;
        assert!(r.schedule_candidates(resources, true).is_err());
        r.schedule = valid;
        r.inputs.clear();
        assert!(r.schedule_candidates(resources, true).is_err());
        Ok(())
    }
}
