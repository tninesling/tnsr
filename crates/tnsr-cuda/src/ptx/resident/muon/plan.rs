//! Shape-specialized matrix kernels. A transpose is an operand access map,
//! so no transpose kernel or padded copy is needed for tall parameters.
use crate::graph::TensorGraph;
use crate::ptx::{PtxTarget, pointwise_launch_config};
use crate::tensor::{Input, TensorExpr};
use crate::tile::{
    DType, MatMulPipeline, MatMulPrecision, MatMulRegion, MatMulSchedule, MatMulSharedLayout,
    TileGraph, TileIR, VirtualTensor,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::LaunchConfig;
use tnsr_cuda_kernels::optimizer::{HEALTH_GROUP_SIZE, muon};

#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    pub id: usize,
    pub config: LaunchConfig,
}

pub(super) struct Plan {
    pub direction: Dispatch,
    pub sums: Vec<Dispatch>,
    pub normalize: Dispatch,
    pub gram: Dispatch,
    pub square: Dispatch,
    pub polynomial: Dispatch,
    pub project: Dispatch,
    pub iterate: Dispatch,
    pub finish: Dispatch,
}

impl Plan {
    pub fn build(
        target: PtxTarget,
        kernels: &mut Vec<TileIR>,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let len = rows
            .checked_mul(cols)
            .context("Muon matrix size overflow")?;
        ensure!(
            len > 0 && u32::try_from(len).is_ok(),
            "invalid Muon matrix size"
        );
        let small = rows.min(cols);
        let gram_len = small * small;
        let mut append = |ir: TileIR, config: LaunchConfig| {
            let id = kernels.len();
            kernels.push(ir);
            Dispatch { id, config }
        };
        let mut pointwise = |ir, n: usize| -> Result<_> {
            Ok(append(ir, pointwise_launch_config(u32::try_from(n)?)))
        };
        let direction = pointwise(muon::direction(len)?, len)?;
        ensure!(
            direction.config.block_dim.0 as usize == HEALTH_GROUP_SIZE,
            "Muon reduction requires 256 threads"
        );
        let mut sums = Vec::new();
        let mut n = len.div_ceil(HEALTH_GROUP_SIZE);
        while n > 1 {
            sums.push(pointwise(muon::sum(n)?, n)?);
            n = n.div_ceil(HEALTH_GROUP_SIZE);
        }
        let normalize = pointwise(muon::normalize(len)?, len)?;
        let polynomial = pointwise(muon::combine(gram_len, true)?, gram_len)?;
        let iterate = pointwise(muon::combine(len, false)?, len)?;
        let finish = pointwise(muon::finish(len)?, len)?;

        // X: rows x cols. For wide X use XXᵀ and P X. For tall X use
        // XᵀX and X P. P = b A + c A² is symmetric in exact arithmetic.
        let mut mm = |m, n, k, transpose| -> Result<_> {
            let (ir, config) = product(target, m, n, k, transpose)?;
            Ok(append(ir, config))
        };
        let gram = mm(
            small,
            small,
            rows.max(cols),
            Some(if rows > cols { 0 } else { 1 }),
        )?;
        let square = mm(small, small, small, None)?;
        let project = mm(rows, cols, small, None)?;
        Ok(Self {
            direction,
            sums,
            normalize,
            gram,
            square,
            polynomial,
            project,
            iterate,
            finish,
        })
    }
}

fn product(
    target: PtxTarget,
    m: usize,
    n: usize,
    k: usize,
    transpose: Option<usize>,
) -> Result<(TileIR, LaunchConfig)> {
    let lhs: TensorExpr<f32> = Input::new("lhs", vec![m, k]).into();
    let rhs: TensorExpr<f32> = Input::new("rhs", vec![k, n]).into();
    let mut graph = TensorGraph::<f32>::new();
    let mm = graph.add_expr(&lhs.matmul(rhs), false);
    let mut region = MatMulRegion::from_graph(&graph, mm, vec![], vec![mm])?;
    ensure!(
        region.inputs.len() == 2
            && region.inputs[0].value == region.lhs_value
            && region.inputs[1].value == region.rhs_value,
        "unexpected Muon matrix ABI"
    );
    if let Some(index) = transpose {
        let input = &mut region.inputs[index];
        input.source_shape.reverse();
        input.tensor = VirtualTensor::identity(input.node, input.source_shape.clone(), DType::F32)
            .permute(&[1, 0])?;
    }
    region.schedule = MatMulSchedule::select_with_resources(
        m,
        n,
        k,
        DType::F32,
        target.matmul_capabilities(),
        MatMulPrecision::AllowTf32,
        target.matmul_resources,
    );
    region.configure_pipeline(
        MatMulSharedLayout::Auto,
        MatMulPipeline::Auto,
        target.supports_async_copy(),
        target.matmul_resources,
    )?;
    let tile = region.schedule.block_tile;
    let grid_y = u32::try_from(m.div_ceil(tile.m))?;
    ensure!(grid_y <= 65535, "Muon matmul exceeds CUDA grid height");
    let config = LaunchConfig {
        grid_dim: (u32::try_from(n.div_ceil(tile.n))?, grid_y, 1),
        block_dim: region.schedule.block_threads,
        shared_mem_bytes: 0,
    };
    let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
    tiles.add_matmul_regions(&[region])?;
    let ir = tiles
        .matmul_region_kernels
        .pop()
        .context("missing Muon matrix kernel")?
        .ir;
    Ok((ir, config))
}
