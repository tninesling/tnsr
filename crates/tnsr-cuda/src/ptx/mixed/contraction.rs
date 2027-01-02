//! Defer contractible indexed operands to the typed matrix planner. Keep
//! the original storage owner and view chain for liveness and readback.
use super::*;
use petgraph::Direction;
use std::collections::HashSet;

pub(super) fn eligible<G>(
    graph: &TensorGraph<f32, G>,
    node: NodeIndex,
    dtypes: &HashMap<NodeIndex, ValueDType>,
) -> bool {
    let mut frontier = vec![node];
    let mut visited = HashSet::new();
    while let Some(next) = frontier.pop() {
        if !visited.insert(next) {
            continue;
        }
        let mut consumers = graph
            .graph
            .neighbors_directed(next, Direction::Outgoing)
            .peekable();
        if consumers.peek().is_none() {
            return false;
        }
        for consumer in consumers {
            if dtypes.get(&consumer) != Some(&ValueDType::BF16) {
                return false;
            }
            match &graph[consumer] {
                TensorGraphNode::MatMul { .. } => {}
                n if is_view(n) || matches!(n, TensorGraphNode::Cast { .. }) => {
                    frontier.push(consumer);
                }
                _ => return false,
            }
        }
    }
    true
}

pub(super) fn narrow(source: &Value, op: &TensorGraphNode<f32>) -> Result<Value> {
    let TensorGraphNode::Narrow { axis, start, shape } = op else {
        anyhow::bail!("expected contraction operand slice");
    };
    let mut value = source.clone();
    let length = *shape.get(*axis).context("invalid contraction slice axis")?;
    value.view = source.view.narrow(*axis, *start, length)?;
    ensure!(
        value.view.shape == *shape,
        "invalid contraction slice shape"
    );
    value.chain.push(op.clone());
    Ok(value)
}

use crate::tile::{MatMulSchedule, indexed_fusion::Op};
use tnsr_compiler::matmul::producers::{Product, candidate};

pub(super) fn plan<G>(
    graph: &TensorGraph<f32, G>,
    topo: &[NodeIndex],
    dtypes: &HashMap<NodeIndex, ValueDType>,
    reserved: &HashSet<NodeIndex>,
    target: PtxTarget,
    precision: MatMulPrecision,
) -> HashMap<NodeIndex, Product> {
    topo.iter()
        .filter_map(|&node| {
            let region = candidate(graph, node, dtypes, reserved, |m, n, k| {
                MatMulSchedule::select_with_resources(
                    m,
                    n,
                    k,
                    DType::BF16,
                    target.matmul_capabilities(),
                    precision,
                    target.matmul_resources,
                )
            })?;
            Some((node, region))
        })
        .collect()
}

fn bind(executor: &MixedExecutor, product: &Product) -> Result<Kernel> {
    let mut operands = product.operands.clone();
    let mut pointers = Vec::new();
    for program in &mut operands {
        for op in &mut program.ops {
            if let Op::Input(slot) = op {
                let source = executor
                    .values
                    .get(&slot.node)
                    .context("operand source unavailable")?;
                ensure!(
                    source.binding.dtype == DType::BF16 && source.view.shape == slot.tensor.shape,
                    "unsupported contraction operand storage"
                );
                slot.tensor = source.view.clone();
                slot.source_shape = source.source_shape.clone();
                pointers.push(source.binding.pointer);
            }
        }
    }
    let matrix = &product.matrix;
    let ir = matrix.lower_with_producers(&operands)?;
    let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
    tiles.matmul_region_kernels = vec![crate::tile::graph::TileRegionKernel { region_id: 0, ir }];
    tiles.optimize_indices()?;
    let ptx =
        PtxGraph::from(tiles).with_target(PtxTarget::from_context(executor.stream.context())?);
    let module = executor
        .stream
        .context()
        .load_module(Ptx::from_src(ptx.to_ptx()))?;
    let function = module.load_function(
        ptx.matmul_region_kernel_name(0)
            .context("missing arithmetic contraction")?,
    )?;
    let tile = matrix.schedule.block_tile;
    Ok(Kernel {
        owner: Some(product.members[0]),
        label: format!(
            "contraction fusion BF16 inputs={} output={:?}",
            pointers.len(),
            matrix.output_shape
        ),
        function,
        config: LaunchConfig {
            grid_dim: (
                u32::try_from(matrix.n.div_ceil(tile.n))?,
                u32::try_from(matrix.m.div_ceil(tile.m))?,
                u32::try_from(matrix.batch_shape.iter().product::<usize>())?,
            ),
            block_dim: matrix.schedule.block_threads,
            shared_mem_bytes: 0,
        },
        pointers,
        zero_before: None,
    })
}

pub(super) fn emit<G>(
    executor: &mut MixedExecutor,
    graph: &TensorGraph<f32, G>,
    node: NodeIndex,
    product: &Product,
    precision: MatMulPrecision,
) -> Result<()> {
    let Ok(mut kernel) = bind(executor, product) else {
        // Late physical layout or target rejection. No allocation or graph
        // mutation has occurred, so the original schedule remains available.
        for &n in product.members.iter().rev() {
            let operands = graph
                .inputs(n)
                .into_iter()
                .map(|i| {
                    executor
                        .values
                        .get(&i)
                        .cloned()
                        .context("materialized contraction input absent")
                })
                .collect::<Result<Vec<_>>>()?;
            let out = executor.operation::<BF16>(
                n,
                &graph[n],
                &operands,
                precision,
                ProgramKernelOptions::default(),
            )?;
            executor.values.insert(n, out);
        }
        return Ok(());
    };
    let (_, output) = executor.alloc(node, product.matrix.output_shape.clone(), DType::BF16)?;
    kernel.pointers.push(output.binding.pointer);
    executor.values.insert(node, output);
    executor.kernels.push(kernel);
    Ok(())
}
