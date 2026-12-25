//! Logical memory requests for the generic tiled GEMM lowering.
//!
//! Counts assume homogeneous storage and dense inputs. Shape guards suppress
//! global tail requests. Extra source masks, backend-specific rewrites, caches,
//! transaction granularity, bank conflicts and spills are outside this model.
//! These are neither DRAM measurements nor shared-memory allocation sizes.

use crate::tile::{MatMulPlan, MatMulRegion, MatMulSchedule, MatMulTile};
use anyhow::{Result, ensure};

/// Bytes requested across the entire grid, including broadcast batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatMulTraffic {
    pub global_bytes: usize,
    pub operand_load_bytes: usize,
    pub epilogue_load_bytes: usize,
    pub output_store_bytes: usize,
    pub shared_bytes: usize,
    pub staging_bytes: usize,
    pub operand_read_bytes: usize,
    /// Both directions of the F32 fragment-to-scalar exchange.
    pub exchange_bytes: usize,
}

// Fusion features use saturating arithmetic. The public estimator also checks
// the totals so search never ranks an overflowing candidate.
fn product(dims: &[usize]) -> usize {
    dims.iter().copied().fold(1, usize::saturating_mul)
}

pub(crate) fn operand_bytes(
    schedule: MatMulSchedule,
    shape: MatMulTile,
    batch: usize,
) -> (usize, usize) {
    let MatMulTile { m, n, k } = shape;
    let tile = schedule.block_tile;
    let rows = m.div_ceil(tile.m);
    let cols = n.div_ceil(tile.n);
    let width = schedule.storage_dtype.size_bytes();
    // Each column tile reloads A, and each row tile reloads B.
    let loads = product(&[
        batch,
        k,
        width,
        cols.saturating_mul(m)
            .saturating_add(rows.saturating_mul(n)),
    ]);
    let per_k = if schedule.plan == MatMulPlan::ScalarF32 {
        let (a, b) = schedule.register_thread_tile().unwrap_or((1, 1));
        let (x, y, z) = schedule.block_threads;
        product(&[x as usize, y as usize, z as usize, a.saturating_add(b)])
    } else {
        // A warp reuses each A/B fragment across all its output fragments.
        // Staging-only warps do not read either operand for MMA.
        let (warp_rows, warp_cols) = schedule.warp_topology;
        tile.m
            .saturating_mul(warp_cols)
            .saturating_add(tile.n.saturating_mul(warp_rows))
    };
    let reads = product(&[batch, rows, cols, k.div_ceil(tile.k), tile.k, per_k, width]);
    (loads, reads)
}

/// Price the candidate assigned to this region. The caller checks schedule
/// legality and resource limits independently of traffic.
pub fn estimate(region: &MatMulRegion) -> Result<MatMulTraffic> {
    let schedule = region.schedule;
    let shape = schedule.logical_shape;
    let tile = schedule.block_tile;
    ensure!(
        (shape.m, shape.n, shape.k) == (region.m, region.n, region.k),
        "GEMM schedule shape differs from region"
    );
    ensure!(
        tile.m > 0 && tile.n > 0 && tile.k > 0,
        "empty GEMM block tile"
    );
    ensure!(
        matches!(schedule.pipeline_stages, 1 | 2),
        "unsupported GEMM pipeline depth"
    );
    let batch = product(&region.batch_shape);
    let width = schedule.storage_dtype.size_bytes();
    let blocks = product(&[batch, shape.m.div_ceil(tile.m), shape.n.div_ceil(tile.n)]);
    let (operand_load_bytes, operand_read_bytes) = operand_bytes(schedule, shape, batch);
    let output = product(&[batch, shape.m, shape.n, width]);
    let epilogue_load_bytes = output.saturating_mul(region.epilogue_inputs().count());
    let output_store_bytes = output.saturating_mul(region.outputs.len());
    let global_bytes = operand_load_bytes
        .saturating_add(epilogue_load_bytes)
        .saturating_add(output_store_bytes);

    // The pipeline zero-fills tails, including the final speculative prefetch
    // in the double-buffered loop. Layout padding is never written.
    let stages = shape
        .k
        .div_ceil(tile.k)
        .saturating_add(schedule.pipeline_stages - 1);
    let staging_bytes = product(&[blocks, stages, tile.k, tile.m.saturating_add(tile.n), width]);
    let exchange_bytes = if schedule.plan == MatMulPlan::ScalarF32 {
        0
    } else {
        // Exchange windows partition the tile without changing total traffic.
        product(&[blocks, tile.m, tile.n, size_of::<f32>(), 2])
    };
    let shared_bytes = staging_bytes
        .saturating_add(operand_read_bytes)
        .saturating_add(exchange_bytes);
    // Valid byte counts are multiples of the operand width (at least two).
    ensure!(
        global_bytes != usize::MAX && shared_bytes != usize::MAX,
        "GEMM traffic overflow"
    );
    Ok(MatMulTraffic {
        global_bytes,
        operand_load_bytes,
        epilogue_load_bytes,
        output_store_bytes,
        shared_bytes,
        staging_bytes,
        operand_read_bytes,
        exchange_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::TensorGraph;
    use crate::tensor::TensorExpr;
    use crate::tile::{
        DType, MatMulCapabilities, MatMulPipeline, MatMulPrecision, MatMulResources,
    };

    #[test]
    fn tails_and_broadcasts_predicate_global_requests_only() {
        let a = TensorExpr::input("a", vec![2, 17, 21]);
        let b = TensorExpr::input("b", vec![21, 21]);
        let mut graph = TensorGraph::<f32>::new();
        let end = graph.add_expr(&(a.clone().matmul(b) + a.clone() + a), false);
        let add = graph.inputs(end)[0];
        let mm = graph.inputs(add)[0];
        let mut region =
            MatMulRegion::from_graph(&graph, mm, vec![add, end], vec![mm, end]).unwrap();
        region.schedule = MatMulSchedule::select_for_dtype(
            17,
            21,
            21,
            DType::F32,
            MatMulCapabilities {
                tf32: false,
                f16: false,
                bf16: false,
            },
            MatMulPrecision::StrictF32,
        );
        let t = estimate(&region).unwrap();
        let output = 2 * 17 * 21 * 4;
        assert_eq!(t.operand_load_bytes, 2 * (2 * 17 * 21 + 2 * 21 * 21) * 4);
        // Both adds reuse the same A element, loaded once by the epilogue.
        assert_eq!(t.epilogue_load_bytes, output);
        assert_eq!(t.output_store_bytes, 2 * output);
        assert_eq!(t.global_bytes, t.operand_load_bytes + 3 * output);
        let blocks = 2 * 2 * 2;
        assert_eq!(t.staging_bytes, blocks * 2 * 16 * (16 + 16) * 4);
        assert_eq!(t.operand_read_bytes, blocks * 2 * 16 * 256 * 2 * 4);
        assert_eq!(t.exchange_bytes, 0);
        assert_eq!(t.shared_bytes, t.staging_bytes + t.operand_read_bytes);
    }

    #[test]
    fn bf16_counts_computing_warps_and_final_prefetch() {
        let a = TensorExpr::input("a", vec![2048, 64]);
        let b = TensorExpr::input("b", vec![64, 256]);
        let mut graph = TensorGraph::<half::bf16>::new();
        let mm = graph.add_expr(&a.matmul(b), false);
        let mut region = MatMulRegion::from_graph(&graph, mm, vec![], vec![mm]).unwrap();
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
        let t = estimate(&region).unwrap();
        let blocks = 32 * 4;
        let stage = blocks * 32 * (64 + 64) * 2;
        assert_eq!(t.operand_load_bytes, 2 * stage);
        assert_eq!(t.staging_bytes, 2 * stage);
        assert_eq!(t.operand_read_bytes, blocks * 64 * 4 * (32 + 32) * 2);
        assert_eq!(t.exchange_bytes, blocks * 64 * 64 * 4 * 2);
        assert_eq!(
            t.shared_bytes,
            t.staging_bytes + t.operand_read_bytes + t.exchange_bytes
        );

        region.schedule = region.schedule.with_pipeline(
            MatMulPipeline::DoubleBuffered,
            true,
            true,
            MatMulResources::default(),
        );
        let pipelined = estimate(&region).unwrap();
        assert_eq!(pipelined.global_bytes, t.global_bytes);
        assert_eq!(pipelined.shared_bytes, t.shared_bytes + stage);
    }

    #[test]
    fn rejects_overflow_and_empty_block_tile() {
        let mut graph = TensorGraph::<f32>::new();
        let a = TensorExpr::input("a", vec![2, 2]);
        let mm = graph.add_expr(&a.clone().matmul(a), false);
        let mut region = MatMulRegion::from_graph(&graph, mm, vec![], vec![mm]).unwrap();
        region.batch_shape = vec![usize::MAX];
        assert!(estimate(&region).is_err());
        region.batch_shape.clear();
        region.schedule.block_tile.m = 0;
        assert!(estimate(&region).is_err());
    }
}
