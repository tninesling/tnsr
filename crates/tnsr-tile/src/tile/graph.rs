use anyhow::Result;
use anyhow::anyhow;

use super::builder::TileIRBuilder;
use super::ir::{
    Conv2dGeometry, DType, Dim, Expr, MatMulLayout, MatMulPlan, MatrixLayout, MaxPool2dGeometry,
    Stmt, TileDType, TileIR, TileVar,
};
use super::matmul_schedule::{MatMulCapabilities, MatMulPrecision, MatMulSchedule};
use super::region::input_coordinate_index;
use super::region::input_element_index;
use super::{FusionRegion, ReductionRegion, RegionInput};
use super::{MatMulRegion, RegionOpKind};
use crate::graph::{TensorGraph, TensorGraphNode};
use crate::tensor;
use petgraph::{Graph, graph::NodeIndex};
use std::collections::HashMap;
use std::collections::HashSet;

#[allow(dead_code)]
#[derive(Clone)]
pub struct TileGraph {
    pub graph: Graph<TileIR, usize>,
    pub region_kernels: Vec<TileRegionKernel>,
    pub reduction_region_kernels: Vec<TileRegionKernel>,
    pub matmul_region_kernels: Vec<TileRegionKernel>,
    pub physical_nodes: Option<HashSet<NodeIndex>>,
}

#[derive(Clone)]
pub struct TileRegionKernel {
    pub region_id: usize,
    pub ir: TileIR,
}

fn conv2d_geometry(
    input: &[usize],
    weight: &[usize],
    output: &[usize],
    stride: usize,
    padding: usize,
) -> Conv2dGeometry {
    assert_eq!(input.len(), 4, "convolution input must be NCHW");
    assert_eq!(weight.len(), 4, "convolution weight must be OIHW");
    assert_eq!(output.len(), 4, "convolution output must be NCHW");
    Conv2dGeometry {
        batch: input[0],
        input_channels: input[1],
        input_height: input[2],
        input_width: input[3],
        output_channels: weight[0],
        output_height: output[2],
        output_width: output[3],
        kernel_height: weight[2],
        kernel_width: weight[3],
        stride,
        padding,
    }
}

fn max_pool2d_geometry(
    input: &[usize],
    output: &[usize],
    kernel_size: usize,
    stride: usize,
) -> MaxPool2dGeometry {
    assert_eq!(input.len(), 4, "max-pool input must be NCHW");
    assert_eq!(output.len(), 4, "max-pool output must be NCHW");
    MaxPool2dGeometry {
        batch: input[0],
        channels: input[1],
        input_height: input[2],
        input_width: input[3],
        output_height: output[2],
        output_width: output[3],
        kernel_size,
        stride,
    }
}

impl<D: TileDType, G> From<TensorGraph<D, G>> for TileGraph {
    fn from(tensor_graph: TensorGraph<D, G>) -> Self {
        Self::from_with_tf32_support(tensor_graph, true)
    }
}

impl TileGraph {
    /// Package standalone kernels in launch order for offline code generation.
    pub fn from_kernels(kernels: impl IntoIterator<Item = TileIR>) -> Result<Self> {
        let mut result = Self::from_graph(&TensorGraph::<f32>::new());
        for kernel in kernels {
            kernel.validate_layouts()?;
            result.graph.add_node(kernel);
        }
        Ok(result)
    }

    /// Validate layouts and optimize indices in physical and diagnostic tile kernels.
    pub fn optimize_indices(&mut self) -> Result<()> {
        // Normalization depends only on the wrapping address expression. Reuse
        // it across kernels, but keep validation and lexical bindings local.
        let mut cache = HashMap::new();
        let regions = self
            .region_kernels
            .iter_mut()
            .chain(&mut self.reduction_region_kernels)
            .chain(&mut self.matmul_region_kernels)
            .map(|kernel| &mut kernel.ir);
        for ir in self.graph.node_weights_mut().chain(regions) {
            ir.validate_layouts()?;
            ir.optimize_indices_cached(&mut cache)?;
        }
        Ok(())
    }

    /// Lower a graph while preserving its host storage dtype.
    pub fn from_graph<D: TileDType, G>(graph: &TensorGraph<D, G>) -> Self {
        Self::from_with_matmul_schedules(graph, true, &HashMap::new())
    }

    pub fn from_with_tf32_support<D: TileDType, G>(
        tensor_graph: TensorGraph<D, G>,
        supports_tf32: bool,
    ) -> Self {
        Self::from_with_matmul_schedules(&tensor_graph, supports_tf32, &HashMap::new())
    }

    pub fn from_with_matmul_schedules<D: TileDType, G>(
        tensor_graph: &TensorGraph<D, G>,
        supports_tf32: bool,
        schedules: &HashMap<NodeIndex, MatMulSchedule>,
    ) -> Self {
        Self::from_with_scheduled_kernels(tensor_graph, supports_tf32, schedules, HashMap::new())
    }

    /// Backend-provided kernels replace individual operations before physical
    /// parameter storage is assigned. Graph indices and edge slots stay intact.
    pub fn from_with_scheduled_kernels<D: TileDType, G>(
        tensor_graph: &TensorGraph<D, G>,
        supports_tf32: bool,
        schedules: &HashMap<NodeIndex, MatMulSchedule>,
        mut kernels: HashMap<NodeIndex, TileIR>,
    ) -> Self {
        // Pre-compute input shapes for MatMul, BroadcastAxis, ReduceAxis, and Transpose nodes
        let mut op_input_shapes: HashMap<NodeIndex, Vec<Vec<usize>>> = HashMap::new();
        for idx in tensor_graph.graph.node_indices() {
            if matches!(
                tensor_graph.graph[idx],
                TensorGraphNode::MatMul { .. }
                    | TensorGraphNode::BroadcastAxis { .. }
                    | TensorGraphNode::ReduceAxis { .. }
                    | TensorGraphNode::Transpose { .. }
                    | TensorGraphNode::Permute { .. }
                    | TensorGraphNode::Narrow { .. }
                    | TensorGraphNode::Concat { .. }
                    | TensorGraphNode::Embedding { .. }
                    | TensorGraphNode::EmbeddingBackward { .. }
                    | TensorGraphNode::IndexedCrossEntropy { .. }
                    | TensorGraphNode::IndexedCrossEntropyBackward { .. }
                    | TensorGraphNode::Conv2d { .. }
                    | TensorGraphNode::ConvTranspose2d { .. }
                    | TensorGraphNode::Conv2dBackwardWeight { .. }
                    | TensorGraphNode::MaxPool2d { .. }
                    | TensorGraphNode::MaxPool2dBackward { .. }
            ) {
                let inputs: Vec<Vec<usize>> = tensor_graph
                    .inputs(idx)
                    .into_iter()
                    .map(|pred_idx| tensor_graph.graph[pred_idx].shape().clone())
                    .collect();
                op_input_shapes.insert(idx, inputs);
            }
        }

        Self {
            graph: tensor_graph.graph.map(
                |idx, node| {
                    if !kernels.is_empty()
                        && let Some(ir) = kernels.remove(&idx)
                    {
                        return ir;
                    }
                    let shape = node.shape().clone();
                    // Get input shapes for operations that need them
                    let input_shapes = op_input_shapes
                        .get(&idx)
                        .map(|v| v.iter().map(|s| s.as_slice()).collect::<Vec<_>>())
                        .unwrap_or_default();
                    let inputs = tensor_graph.inputs(idx);
                    let index_slot = match node {
                        TensorGraphNode::Embedding { .. }
                        | TensorGraphNode::IndexedCrossEntropy { .. }
                        | TensorGraphNode::IndexedCrossEntropyBackward { .. } => Some(1),
                        TensorGraphNode::EmbeddingBackward { .. } => Some(0),
                        _ => None,
                    };
                    let typed_slot = index_slot.filter(|&slot| {
                        matches!(
                            tensor_graph[inputs[slot]],
                            TensorGraphNode::IndexSource { .. }
                        )
                    });
                    let mut ir = Self::lower_node(
                        node.clone(),
                        D::TILE_DTYPE,
                        &shape,
                        &input_shapes,
                        typed_slot.is_some(),
                        supports_tf32,
                        schedules.get(&idx).copied(),
                    );
                    if let Some(slot) = typed_slot {
                        ir.params[slot].dtype = DType::U32;
                    }
                    ir
                },
                |_, e| *e,
            ),
            region_kernels: Vec::new(),
            reduction_region_kernels: Vec::new(),
            matmul_region_kernels: Vec::new(),
            physical_nodes: None,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn schedule_conv_weight_reductions(&mut self) {
        for ir in self.graph.node_weights_mut() {
            if ir.params.iter().any(|param| param.dtype != DType::F32) {
                continue;
            }
            let geometry = ir.body.stmts.iter().find_map(|stmt| match stmt {
                super::Stmt::Conv2dBackwardWeight { geometry } => Some(*geometry),
                _ => None,
            });
            let Some(geometry) = geometry else { continue };
            let threads = super::convolution::weight_gradient_threads(geometry);
            if threads == 1 {
                continue;
            }
            // Every block owns a valid weight. Removing the per-thread logical
            // output guard keeps every lane alive through the block barriers.
            ir.body
                .stmts
                .retain(|stmt| !matches!(stmt, super::Stmt::BoundsCheck { .. }));
            for stmt in &mut ir.body.stmts {
                if matches!(stmt, super::Stmt::Conv2dBackwardWeight { .. }) {
                    *stmt = super::Stmt::Conv2dBackwardWeightTree { geometry, threads };
                }
            }
        }
    }

    pub fn add_fusion_regions(&mut self, regions: &[FusionRegion]) -> Result<()> {
        self.region_kernels = regions
            .iter()
            .enumerate()
            .map(|(region_id, region)| {
                Ok(TileRegionKernel {
                    region_id,
                    ir: region.lower_to_tile_ir(region_id)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    pub fn add_reduction_regions(&mut self, regions: &[ReductionRegion]) -> Result<()> {
        self.reduction_region_kernels = regions
            .iter()
            .enumerate()
            .map(|(region_id, region)| {
                Ok(TileRegionKernel {
                    region_id,
                    ir: region.lower_to_tile_ir(region_id)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    pub fn add_matmul_regions(&mut self, regions: &[MatMulRegion]) -> Result<()> {
        self.matmul_region_kernels = regions
            .iter()
            .enumerate()
            .map(|(region_id, region)| {
                Ok(TileRegionKernel {
                    region_id,
                    ir: Self::lower_matmul_region(region, region_id)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    /// Materialize the complete composed view, rather than its final operation
    /// alone: preceding views may still alias non-contiguous source storage.
    pub fn set_materialized_view(
        &mut self,
        node: NodeIndex,
        view: &super::VirtualTensor,
        source_shape: &[usize],
    ) -> Result<()> {
        self.set_materialized_view_dtype(node, view, source_shape, view.dtype)
    }

    /// Materialize a view and convert its physical storage in one pass.
    pub fn set_materialized_view_dtype(
        &mut self,
        node: NodeIndex,
        view: &super::VirtualTensor,
        source_shape: &[usize],
        output_dtype: DType,
    ) -> Result<()> {
        let input = RegionInput {
            node: view.source,
            value: super::region::RegionValue(0),
            tensor: view.clone(),
            source_shape: source_shape.to_vec(),
        };
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("materialize_view");
        builder.add_param("input", view.dtype, true);
        builder.add_param("output", output_dtype, false);
        builder.bounds_check(view.shape.iter().product());
        let linear = Self::global_tid();
        let offset = input_element_index(&input, &view.shape, &linear)?;
        let register_dtype = if output_dtype == view.dtype {
            view.dtype
        } else {
            DType::F32
        };
        let value = builder.alloc_register(register_dtype, 1, 1);
        builder.load_global_to_shared(value, "input", offset, Expr::Const(0));
        builder.store("output", value, linear, Expr::Const(0));
        self.graph[node] = builder.finish();
        Ok(())
    }

    pub fn set_physical_nodes(&mut self, nodes: HashSet<NodeIndex>) {
        self.physical_nodes = Some(nodes);
    }

    #[allow(dead_code)]
    fn lower_node<D: TileDType>(
        node: TensorGraphNode<D>,
        dtype: DType,
        shape: &[usize],
        input_shapes: &[&[usize]],
        typed_indices: bool,
        supports_tf32: bool,
        schedule: Option<MatMulSchedule>,
    ) -> TileIR {
        match node {
            TensorGraphNode::FakeFp8 { .. } | TensorGraphNode::FakeQuantize { .. } => {
                unreachable!("fake quantization needs a scheduled backend kernel")
            }
            TensorGraphNode::Linear { .. } | TensorGraphNode::Cast { .. } => {
                panic!("mixed casts require MixedExecutor")
            }
            TensorGraphNode::Constant { data, .. } => Self::lower_constant(dtype, data, shape),
            TensorGraphNode::Input { name, .. } => Self::lower_input(dtype, name, shape),
            TensorGraphNode::IndexSource { .. } => Self::lower_view(),
            TensorGraphNode::Parameter { id, data, .. } => {
                Self::lower_parameter(dtype, id, data, shape)
            }
            TensorGraphNode::Unary { op, .. } => Self::lower_unary(dtype, op, shape),
            #[cfg(feature = "fusion")]
            TensorGraphNode::FusedUnary { ops, .. } => Self::lower_fused_unary(dtype, &ops, shape),
            TensorGraphNode::Binary { op, .. } => Self::lower_binary(dtype, op, shape),
            TensorGraphNode::MatMul { .. } => {
                assert!(
                    shape.len() >= 2 && input_shapes.iter().all(|input| input.len() >= 2),
                    "matmul requires rank >= 2"
                );
                let m = shape[shape.len() - 2];
                let n = shape[shape.len() - 1];
                let k = input_shapes[0][input_shapes[0].len() - 1];
                Self::lower_matmul_impl(
                    m,
                    n,
                    k,
                    schedule.unwrap_or_else(|| {
                        MatMulSchedule::select_for_dtype(
                            m,
                            n,
                            k,
                            dtype,
                            MatMulCapabilities {
                                tf32: supports_tf32,
                                f16: supports_tf32,
                                bf16: supports_tf32,
                            },
                            MatMulPrecision::AllowTf32,
                        )
                    }),
                    None,
                    None,
                    (false, false),
                )
            }
            TensorGraphNode::Embedding { .. } => {
                let weight_shape = input_shapes[0];
                assert_eq!(weight_shape.len(), 2, "embedding weight must have rank 2");
                Self::lower_embedding(
                    dtype,
                    weight_shape[0],
                    weight_shape[1],
                    input_shapes[1],
                    typed_indices,
                )
            }
            TensorGraphNode::EmbeddingBackward { .. } => {
                assert_eq!(shape.len(), 2, "embedding gradient must have rank 2");
                Self::lower_embedding_backward(dtype, shape[0], shape[1], input_shapes[0])
            }
            TensorGraphNode::IndexedCrossEntropy { .. } => {
                let logits_shape = input_shapes[0];
                let vocabulary = *logits_shape
                    .last()
                    .expect("indexed cross entropy logits must have rank >= 1");
                Self::lower_indexed_cross_entropy(dtype, vocabulary, shape.iter().product())
            }
            TensorGraphNode::IndexedCrossEntropyBackward { .. } => {
                let vocabulary = *shape
                    .last()
                    .expect("indexed cross entropy gradient must have rank >= 1");
                Self::lower_indexed_cross_entropy_backward(
                    dtype,
                    vocabulary,
                    input_shapes[1].iter().product(),
                )
            }
            TensorGraphNode::Narrow { axis, start, .. } => {
                super::segments::narrow(dtype, input_shapes[0], shape, axis, start)
            }
            TensorGraphNode::Concat { axis, .. } => {
                super::segments::concat(dtype, input_shapes, shape, axis)
            }
            TensorGraphNode::Transpose { .. } => {
                let input_shape = input_shapes.first().map(|s| s.to_vec()).unwrap_or_default();
                let mut axes: Vec<usize> = (0..input_shape.len()).collect();
                let rank = axes.len();
                assert!(rank >= 2, "transpose requires rank >= 2");
                axes.swap(rank - 2, rank - 1);
                Self::lower_reindex(dtype, input_shape, shape, axes)
            }
            TensorGraphNode::Permute { axes, .. } => {
                let input_shape = input_shapes.first().map(|s| s.to_vec()).unwrap_or_default();
                Self::lower_reindex(dtype, input_shape, shape, axes)
            }
            TensorGraphNode::BroadcastAxis { axis, .. } => {
                let input_shape = input_shapes.first().map(|s| s.to_vec()).unwrap_or_default();
                Self::lower_broadcast_axis(dtype, axis, input_shape, shape)
            }
            TensorGraphNode::ReduceAxis { op, axis, .. } => {
                let input_shape = input_shapes.first().map(|s| s.to_vec()).unwrap_or_default();
                Self::lower_reduce_axis(dtype, op, axis, input_shape, shape)
            }
            TensorGraphNode::Gt { .. } => Self::lower_gt(dtype, shape),
            TensorGraphNode::Mask { .. } => Self::lower_mask(dtype, shape),
            TensorGraphNode::Conv2d {
                stride, padding, ..
            } => Self::lower_conv2d(
                dtype,
                input_shapes[0],
                input_shapes[1],
                shape,
                stride,
                padding,
            ),
            TensorGraphNode::ConvTranspose2d {
                stride, padding, ..
            } => Self::lower_conv_transpose2d(
                dtype,
                input_shapes[0],
                input_shapes[1],
                shape,
                stride,
                padding,
            ),
            TensorGraphNode::Conv2dBackwardWeight {
                stride, padding, ..
            } => Self::lower_conv2d_backward_weight(
                dtype,
                input_shapes[0],
                input_shapes[1],
                shape,
                stride,
                padding,
            ),
            TensorGraphNode::MaxPool2d {
                kernel_size,
                stride,
                ..
            } => Self::lower_max_pool2d(dtype, input_shapes[0], shape, kernel_size, stride),
            TensorGraphNode::MaxPool2dBackward {
                kernel_size,
                stride,
                ..
            } => Self::lower_max_pool2d_backward(
                dtype,
                input_shapes[0],
                input_shapes[1],
                kernel_size,
                stride,
            ),
            TensorGraphNode::Flatten { .. } | TensorGraphNode::Reshape { .. } => Self::lower_view(),
        }
    }

    fn lower_embedding(
        dtype: DType,
        vocabulary: usize,
        width: usize,
        indices_shape: &[usize],
        typed_indices: bool,
    ) -> TileIR {
        let index_count = indices_shape.iter().product();
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("embedding");
        builder.add_param("weight", dtype, true);
        builder.add_param("indices", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(index_count * width);
        if typed_indices {
            use super::{ScalarBuilder, ScalarMemory::Global};
            let mut b = ScalarBuilder::default();
            let tid = Self::global_tid();
            let width = width.max(1);
            let row = b.load_index(
                "row",
                "indices",
                Expr::FloorDiv(Box::new(tid.clone()), width),
            );
            let col = Expr::Mod(Box::new(tid.clone()), width);
            let value = b.gather(Global("weight".into()), row, width, col);
            b.store(Global("output".into()), tid, value);
            builder.extend_body(b.stmts);
        } else {
            builder.embedding(vocabulary, width, index_count);
        }
        builder.finish()
    }

    fn lower_embedding_backward(
        dtype: DType,
        vocabulary: usize,
        width: usize,
        indices_shape: &[usize],
    ) -> TileIR {
        let index_count = indices_shape.iter().product();
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("embedding_backward");
        builder.add_param("indices", dtype, true);
        builder.add_param("grad_output", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(if dtype == DType::F32 {
            index_count * width
        } else {
            vocabulary * width
        });
        builder.embedding_backward(vocabulary, width, index_count);
        builder.finish()
    }

    fn lower_indexed_cross_entropy(dtype: DType, vocabulary: usize, row_count: usize) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("indexed_cross_entropy");
        builder.add_param("logits", dtype, true);
        builder.add_param("targets", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(row_count);
        builder.indexed_cross_entropy(vocabulary, row_count);
        builder.finish()
    }

    fn lower_indexed_cross_entropy_backward(
        dtype: DType,
        vocabulary: usize,
        row_count: usize,
    ) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("indexed_cross_entropy_backward");
        builder.add_param("logits", dtype, true);
        builder.add_param("targets", dtype, true);
        builder.add_param("grad_output", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(row_count * vocabulary);
        builder.indexed_cross_entropy_backward(vocabulary, row_count);
        builder.finish()
    }

    fn lower_conv2d(
        dtype: DType,
        input: &[usize],
        weight: &[usize],
        output: &[usize],
        stride: usize,
        padding: usize,
    ) -> TileIR {
        let geometry = conv2d_geometry(input, weight, output, stride, padding);
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("conv2d");
        builder.add_param("input", dtype, true);
        builder.add_param("weight", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(output.iter().product());
        builder.conv2d(geometry);
        builder.finish()
    }

    fn lower_conv_transpose2d(
        dtype: DType,
        grad_output: &[usize],
        weight: &[usize],
        output: &[usize],
        stride: usize,
        padding: usize,
    ) -> TileIR {
        let geometry = conv2d_geometry(output, weight, grad_output, stride, padding);
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("conv_transpose2d");
        builder.add_param("grad_output", dtype, true);
        builder.add_param("weight", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(output.iter().product());
        builder.conv_transpose2d(geometry);
        builder.finish()
    }

    fn lower_conv2d_backward_weight(
        dtype: DType,
        input: &[usize],
        grad_output: &[usize],
        output: &[usize],
        stride: usize,
        padding: usize,
    ) -> TileIR {
        let geometry = conv2d_geometry(input, output, grad_output, stride, padding);
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("conv2d_backward_weight");
        builder.add_param("input", dtype, true);
        builder.add_param("grad_output", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(output.iter().product());
        builder.conv2d_backward_weight(geometry);
        builder.finish()
    }

    fn lower_max_pool2d(
        dtype: DType,
        input: &[usize],
        output: &[usize],
        kernel_size: usize,
        stride: usize,
    ) -> TileIR {
        let geometry = max_pool2d_geometry(input, output, kernel_size, stride);
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("max_pool2d");
        builder.add_param("input", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(output.iter().product());
        builder.max_pool2d(geometry);
        builder.finish()
    }

    fn lower_max_pool2d_backward(
        dtype: DType,
        input: &[usize],
        pooled: &[usize],
        kernel_size: usize,
        stride: usize,
    ) -> TileIR {
        let geometry = max_pool2d_geometry(input, pooled, kernel_size, stride);
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("max_pool2d_backward");
        builder.add_param("input", dtype, true);
        builder.add_param("pooled", dtype, true);
        builder.add_param("grad_output", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(input.iter().product());
        builder.max_pool2d_backward(geometry);
        builder.finish()
    }

    /// Lower one planned matrix region without rebuilding the surrounding graph.
    pub fn lower_matmul_region(region: &MatMulRegion, region_id: usize) -> Result<TileIR> {
        let operand = |value| {
            region
                .inputs
                .iter()
                .find(|input| input.value == value)
                .ok_or_else(|| anyhow!("matmul operand binding is unavailable"))
        };
        let staging = (
            stage_rows_contiguously(operand(region.lhs_value)?)?,
            stage_rows_contiguously(operand(region.rhs_value)?)?,
        );
        let address = |value, shape: &[usize], row: Expr, col: Expr| {
            let input = region
                .inputs
                .iter()
                .find(|input| input.value == value)
                .ok_or_else(|| anyhow!("matmul operand binding is unavailable"))?;
            let batch = &shape[..shape.len() - 2];
            let mut stride = 1;
            let mut coordinates = Vec::new();
            for (&extent, &output_extent) in batch.iter().rev().zip(region.batch_shape.iter().rev())
            {
                coordinates.push(if extent == 1 {
                    Expr::Const(0)
                } else {
                    Expr::Mod(
                        Box::new(Expr::FloorDiv(Box::new(Expr::BlockIdx(Dim::Z)), stride)),
                        extent,
                    )
                });
                stride *= output_extent;
            }
            coordinates.reverse();
            coordinates.extend([row, col]);
            input_coordinate_index(input, &coordinates)
        };
        let tile = region.schedule.block_tile;
        let staging_rounds = tile.k * tile.m.max(tile.n) / region.schedule.thread_count();
        let indices = (0..staging_rounds)
            .map(|round| {
                let ((a_row, a_col), (b_row, b_col)) =
                    matmul_operand_coordinates(region.schedule, staging, round);
                Ok((
                    address(region.lhs_value, &region.lhs_shape, a_row, a_col)?,
                    address(region.rhs_value, &region.rhs_shape, b_row, b_col)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::lower_matmul_impl(
            region.m,
            region.n,
            region.k,
            region.schedule,
            Some((region, region_id)),
            Some(indices),
            staging,
        ))
    }

    fn lower_matmul_impl(
        m: usize,
        n: usize,
        k: usize,
        schedule: MatMulSchedule,
        region: Option<(&MatMulRegion, usize)>,
        operand_indices: Option<Vec<(Expr, Expr)>>,
        staging: (bool, bool),
    ) -> TileIR {
        let dtype = schedule.storage_dtype;
        let mut builder = TileIRBuilder::new();
        if let Some((_, region_id)) = region {
            builder.start_kernel(&format!("matmul_region_{region_id}"));
        } else {
            builder.start_kernel("matmul");
        }

        let (a_param, b_param) = if let Some((region, _)) = region {
            for index in 0..region.inputs.len() {
                builder.add_param(&format!("input_{index}"), dtype, true);
            }
            for index in 0..region.outputs.len() {
                builder.add_param(&format!("output_{index}"), dtype, false);
            }
            // Region construction guarantees that both operand SSA values are
            // represented in the input table, including when they alias.
            let names: HashMap<_, _> = region
                .inputs
                .iter()
                .enumerate()
                .map(|(index, input)| (input.value, format!("input_{index}")))
                .collect();
            (
                names[&region.lhs_value].clone(),
                names[&region.rhs_value].clone(),
            )
        } else {
            builder.add_param("A", dtype, true);
            builder.add_param("B", dtype, true);
            builder.add_param("C", dtype, false);
            ("A".to_string(), "B".to_string())
        };

        let (tile_m, tile_n, tile_k) = (
            schedule.block_tile.m,
            schedule.block_tile.n,
            schedule.block_tile.k,
        );
        let threads = schedule.thread_count();
        let plan = schedule.plan;
        let operand_dtype = schedule.shared_operand_dtype();
        let a_batch = region
            .map(|(region, _)| batch_element_offset(&region.batch_shape, &region.lhs_shape))
            .unwrap_or(Expr::Const(0));
        let b_batch = region
            .map(|(region, _)| batch_element_offset(&region.batch_shape, &region.rhs_shape))
            .unwrap_or(Expr::Const(0));
        let output_batch = if region.is_some() {
            Expr::BlockIdx(Dim::Z) * (m * n)
        } else {
            Expr::Const(0)
        };

        let arena = (schedule.reuse_shared_memory && plan != MatMulPlan::ScalarF32)
            .then(|| builder.alloc_shared_arena(schedule.shared_mem_bytes()));
        let a_bytes = schedule
            .operand_layouts
            .0
            .allocation_bytes(tile_m, tile_k, operand_dtype);
        let b_bytes = schedule
            .operand_layouts
            .1
            .allocation_bytes(tile_k, tile_n, operand_dtype);
        let allocate_operand = |builder: &mut TileIRBuilder, lhs, stage| {
            let (rows, cols, layout, within_stage) = if lhs {
                (tile_m, tile_k, schedule.operand_layouts.0, 0)
            } else {
                (tile_k, tile_n, schedule.operand_layouts.1, a_bytes)
            };
            if let Some(arena) = arena {
                builder.view_shared_arena(
                    arena,
                    stage * (a_bytes + b_bytes) + within_stage,
                    operand_dtype,
                    rows,
                    cols,
                    layout,
                )
            } else {
                builder.alloc_shared_layout(operand_dtype, rows, cols, layout)
            }
        };
        let a_smem = allocate_operand(&mut builder, true, 0);
        let b_smem = allocate_operand(&mut builder, false, 0);
        let next_buffers = (schedule.pipeline_stages == 2).then(|| {
            (
                allocate_operand(&mut builder, true, 1),
                allocate_operand(&mut builder, false, 1),
            )
        });
        let c_smem = match plan {
            MatMulPlan::ScalarF32 => None,
            _ if arena.is_some() => None,
            MatMulPlan::TensorCoreTf32
            | MatMulPlan::TensorCoreTf32x3
            | MatMulPlan::TensorCoreF16
            | MatMulPlan::TensorCoreBF16 => Some(builder.alloc_shared(DType::F32, tile_m, tile_n)),
        };

        // Allocate register tiles for computation
        let c_reg = match plan {
            MatMulPlan::ScalarF32 => match schedule.accumulator_layout {
                super::MatMulAccumulatorLayout::ThreadArray { elements } => {
                    builder.alloc_register_array(tile_m, tile_n, elements)
                }
                _ => builder.alloc_register(DType::F32, tile_m, tile_n),
            },
            MatMulPlan::TensorCoreTf32
            | MatMulPlan::TensorCoreTf32x3
            | MatMulPlan::TensorCoreF16
            | MatMulPlan::TensorCoreBF16 => {
                builder.alloc_fragment(DType::F32, tile_m, tile_n, schedule)
            }
        };

        // Initialize accumulator
        builder.zero(c_reg);

        // Calculate number of K tiles needed
        let k_tiles = k.div_ceil(tile_k);

        let load = |builder: &mut TileIRBuilder,
                    dest,
                    src: &str,
                    index,
                    bounds,
                    coordinates,
                    layout,
                    asynchronous| {
            if schedule.pipeline_stages == 2 && asynchronous {
                builder.copy_global_to_shared_indexed(
                    dest,
                    src,
                    index,
                    bounds,
                    coordinates,
                    layout,
                    schedule.copy_bytes,
                );
            } else {
                builder.load_global_to_shared_indexed(
                    dest,
                    src,
                    index,
                    bounds,
                    coordinates,
                    layout,
                );
            }
        };
        let stage = |builder: &mut TileIRBuilder, buffers: (TileVar, TileVar), k_index: Expr| {
            // Issue asynchronous movement before the scalar operand's loads.
            let order = if schedule.async_operands == (false, true) {
                [false, true]
            } else {
                [true, false]
            };
            for lhs in order {
                let (rows, cols, dest, param, batch, layout, asynchronous) = if lhs {
                    (
                        tile_m,
                        tile_k,
                        buffers.0,
                        &a_param,
                        &a_batch,
                        MatrixLayout {
                            rows: m,
                            cols: k,
                            row_stride: k,
                        },
                        schedule.async_operands.0,
                    )
                } else {
                    (
                        tile_k,
                        tile_n,
                        buffers.1,
                        &b_param,
                        &b_batch,
                        MatrixLayout {
                            rows: k,
                            cols: n,
                            row_stride: n,
                        },
                        schedule.async_operands.1,
                    )
                };
                for round in 0..(rows * cols).div_ceil(threads * schedule.copy_group(lhs)) {
                    let (a, b) = matmul_operand_coordinates(schedule, staging, round);
                    let (row, col) = if lhs { a } else { b };
                    let (row, col) = (with_k_tile(&row, &k_index), with_k_tile(&col, &k_index));
                    let index = operand_indices
                        .as_ref()
                        .map(|indices| {
                            with_k_tile(
                                if lhs {
                                    &indices[round].0
                                } else {
                                    &indices[round].1
                                },
                                &k_index,
                            )
                        })
                        .unwrap_or_else(|| {
                            batch.clone() + row.clone() * layout.row_stride + col.clone()
                        });
                    load(
                        builder,
                        dest,
                        param,
                        index,
                        (row, col),
                        operand_staging_coordinates(
                            schedule,
                            lhs,
                            if lhs { staging.0 } else { staging.1 },
                            round,
                        ),
                        layout,
                        asynchronous,
                    );
                }
            }
        };
        if let Some(next) = next_buffers {
            // Each committed group writes one stage. The wait + barrier publishes
            // the current stage and retires the previous iteration's reads before
            // that other stage is overwritten. The final drain retires the tail.
            stage(&mut builder, (a_smem, b_smem), Expr::Const(0));
            builder.async_commit();
            builder.for_loop("k_tile", 0, k_tiles as i64, |builder, _| {
                let current = Expr::BitAnd(Box::new(Expr::Var("k_tile".into())), 1);
                let next_stage =
                    Expr::BitAnd(Box::new(Expr::Var("k_tile".into()) + Expr::Const(1)), 1);
                let a_current = builder.select_shared_stage(a_smem, next.0, current.clone());
                let b_current = builder.select_shared_stage(b_smem, next.1, current);
                let a_next = builder.select_shared_stage(a_smem, next.0, next_stage.clone());
                let b_next = builder.select_shared_stage(b_smem, next.1, next_stage);
                builder.async_wait();
                builder.barrier();
                stage(
                    builder,
                    (a_next, b_next),
                    Expr::Var("k_tile".into()) + Expr::Const(1),
                );
                builder.async_commit();
                builder.matmul(c_reg, a_current, b_current, MatMulLayout::NN, schedule);
            });
            // Drain the final zero-filled prefetch before shared memory is reused.
            builder.async_wait();
            builder.barrier();
        } else {
            builder.for_loop("k_tile", 0, k_tiles as i64, |builder, _| {
                stage(builder, (a_smem, b_smem), Expr::Var("k_tile".into()));
                builder.barrier();
                builder.matmul(c_reg, a_smem, b_smem, MatMulLayout::NN, schedule);
                builder.barrier();
            });
        }

        // Both paths retire every operand reader before this phase transition:
        // synchronous iterations end with a block barrier; the asynchronous
        // path additionally drains its final speculative prefetch. Zero K has
        // no live operand reads; any speculative shared writes are drained
        // above. Only now may F32 exchange overwrite their bytes.
        if let Some(arena) = arena.filter(|_| schedule.supports_streamed_fragment_windows()) {
            // The policy admits one plain matmul output only. Other epilogues
            // use the existing full-tile path, whose bounds validation rejects
            // an invalid manually-forged streamed schedule instead of dropping SSA.
            let plain = region.is_none_or(|(r, _)| {
                r.epilogue_operations.is_empty()
                    && r.outputs.len() == 1
                    && r.outputs[0].value == r.matmul_value
            });
            if plain {
                #[cfg(any(test, feature = "test-support"))]
                if schedule.is_four_warp_wide_exchange_diagnostic() {
                    let scratch = builder.view_shared_arena(
                        arena,
                        0,
                        DType::F32,
                        64,
                        128,
                        super::SharedLayout::row_major(128),
                    );
                    for (pass, origin) in [(0usize, 0usize), (2, 0)].into_iter().enumerate() {
                        builder.store_accumulator_window(scratch, c_reg, origin, (2, 4));
                        builder.barrier();
                        builder.for_loop(
                            &format!("square_output_round_{pass}"),
                            0,
                            64,
                            |builder, round| {
                                let index = Expr::Var(round) * schedule.thread_count()
                                    + Expr::ThreadIdx(Dim::Y) * schedule.block_threads.0 as usize
                                    + Expr::ThreadIdx(Dim::X);
                                let sr = Expr::FloorDiv(Box::new(index.clone()), 128);
                                let sc = Expr::Mod(Box::new(index), 128);
                                let lr = Expr::FloorDiv(Box::new(sr.clone()), 32) * 64usize
                                    + Expr::Const((origin.0 * 16) as i64)
                                    + Expr::Mod(Box::new(sr.clone()), 32);
                                let lc = Expr::FloorDiv(Box::new(sc.clone()), 64) * 64usize
                                    + Expr::Mod(Box::new(sc.clone()), 64);
                                let scalar = builder.alloc_register(DType::F32, 1, 1);
                                builder.extract_scalar(scalar, scratch, (sr, sc));
                                let (br, bc) = matmul_block_coordinates(schedule);
                                let row = br * tile_m + lr;
                                let col = bc * tile_n + lc;
                                let layout = MatrixLayout {
                                    rows: m,
                                    cols: n,
                                    row_stride: n,
                                };
                                if region.is_some() {
                                    let index =
                                        output_batch.clone() + row.clone() * n + col.clone();
                                    builder.store_global_indexed(
                                        "output_0",
                                        scalar,
                                        index,
                                        (row, col),
                                        layout,
                                    );
                                } else {
                                    builder.store_global_predicated("C", scalar, row, col, layout);
                                }
                            },
                        );
                        // All readers retire before the second window overwrites.
                        if pass == 0 {
                            builder.barrier();
                        }
                    }
                    return builder.finish();
                }
                let window_rows = 16 * schedule.warp_topology.0;
                let scratch = builder.view_shared_arena(
                    arena,
                    0,
                    DType::F32,
                    window_rows,
                    64,
                    super::SharedLayout::row_major(64),
                );
                let origins = (0..schedule.warp_fragments.0)
                    .flat_map(|m| [0, 2].map(|n| (m, n)))
                    .collect::<Vec<_>>();
                let windows = origins.len();
                for (pass, origin) in origins.into_iter().enumerate() {
                    builder.store_accumulator_window(scratch, c_reg, origin, (1, 2));
                    builder.barrier();
                    // A counted loop bounds scalar/address live ranges within
                    // this window. Its iteration/store order is the original
                    // increasing 0..16 thread-local ownership sequence.
                    builder.for_loop(
                        &format!("square_output_round_{pass}"),
                        0,
                        16,
                        |builder, round| {
                            let index = Expr::Var(round) * schedule.thread_count()
                                + Expr::ThreadIdx(Dim::Y) * schedule.block_threads.0 as usize
                                + Expr::ThreadIdx(Dim::X);
                            let sr = Expr::FloorDiv(Box::new(index.clone()), 64);
                            let sc = Expr::Mod(Box::new(index), 64);
                            let lr = Expr::FloorDiv(Box::new(sr.clone()), 16)
                                * (16 * schedule.warp_fragments.0)
                                + Expr::Const((origin.0 * 16) as i64)
                                + Expr::Mod(Box::new(sr.clone()), 16);
                            let lc = Expr::FloorDiv(Box::new(sc.clone()), 32) * 64usize
                                + Expr::Const((origin.1 * 16) as i64)
                                + Expr::Mod(Box::new(sc.clone()), 32);
                            let scalar = builder.alloc_register(DType::F32, 1, 1);
                            builder.extract_scalar(scalar, scratch, (sr, sc));
                            let (br, bc) = matmul_block_coordinates(schedule);
                            let row = br * tile_m + lr;
                            let col = bc * tile_n + lc;
                            let layout = MatrixLayout {
                                rows: m,
                                cols: n,
                                row_stride: n,
                            };
                            if region.is_some() {
                                let index = output_batch.clone() + row.clone() * n + col.clone();
                                builder.store_global_indexed(
                                    "output_0",
                                    scalar,
                                    index,
                                    (row, col),
                                    layout,
                                );
                            } else {
                                builder.store_global_predicated("C", scalar, row, col, layout);
                            }
                        },
                    );
                    // Every last shared reader retires before the next window.
                    // The final window needs no barrier because the kernel ends.
                    if pass + 1 != windows {
                        builder.barrier();
                    }
                }
                return builder.finish();
            }
        }
        let c_smem = if let Some(arena) = arena {
            Some(builder.view_shared_arena(
                arena,
                0,
                DType::F32,
                tile_m,
                tile_n,
                super::SharedLayout::row_major(tile_n),
            ))
        } else {
            c_smem
        };
        if let Some(c_smem) = c_smem {
            builder.convert_layout(c_smem, c_reg);
            builder.barrier();
        }
        let output = |builder: &mut TileIRBuilder, round: usize| {
            let (local_row, local_col) = schedule
                .register_accumulator_coordinates(round)
                .filter(|_| schedule.register_thread_tile() == Some((4, 4)))
                .unwrap_or_else(|| tile_thread_coordinates(schedule, tile_m, tile_n, false, round));
            // Pointwise consumers require one scalar per thread. Scalar accumulators
            // already match; fragment accumulators need an explicit shared exchange.
            let matmul_element = if let Some(c_smem) = c_smem {
                let scalar = builder.alloc_register(DType::F32, 1, 1);
                builder.extract_scalar(scalar, c_smem, (local_row.clone(), local_col.clone()));
                scalar
            } else if matches!(
                schedule.accumulator_layout,
                super::MatMulAccumulatorLayout::ThreadArray { .. }
            ) {
                let scalar = builder.alloc_register(DType::F32, 1, 1);
                builder.extract_register(scalar, c_reg, round);
                scalar
            } else {
                c_reg
            };

            // Each round extracts and stores one output per thread.
            let (block_row, block_col) = matmul_block_coordinates(schedule);
            let global_row = block_row * tile_m + local_row;
            let global_col = block_col * tile_n + local_col;
            let output_layout = MatrixLayout {
                rows: m,
                cols: n,
                row_stride: n,
            };
            if let Some((region, _)) = region {
                let mut registers = HashMap::new();
                registers.insert(region.matmul_value, matmul_element);
                let linear_element = output_batch.clone()
                    + Expr::Add(
                        Box::new(Expr::Mul(
                            Box::new(global_row.clone()),
                            Box::new(Expr::Const(n as i64)),
                        )),
                        Box::new(global_col.clone()),
                    );
                for (index, input) in region.epilogue_inputs() {
                    let value = builder.alloc_register(DType::F32, 1, 1);
                    let element_index =
                        input_element_index(input, &region.output_shape, &linear_element)
                            .expect("matmul epilogue input access is invalid");
                    builder.load_global_predicated(
                        value,
                        &format!("input_{index}"),
                        element_index,
                        global_row.clone(),
                        global_col.clone(),
                        output_layout,
                    );
                    registers.insert(input.value, value);
                }
                for operation in &region.epilogue_operations {
                    let output = builder.alloc_register(DType::F32, 1, 1);
                    let register = |value| {
                        *registers
                            .get(&value)
                            .expect("matmul epilogue SSA value is unavailable")
                    };
                    match operation.kind {
                        RegionOpKind::Unary { op, input } => match op {
                            tensor::UnaryOp::Neg => builder.neg(output, register(input)),
                            tensor::UnaryOp::Exp => builder.exp(output, register(input)),
                            tensor::UnaryOp::Log => builder.log(output, register(input)),
                            tensor::UnaryOp::Relu => builder.relu(output, register(input)),
                        },
                        RegionOpKind::Binary { op, lhs, rhs } => match op {
                            tensor::BinaryOp::Add => {
                                builder.add(output, register(lhs), register(rhs))
                            }
                            tensor::BinaryOp::Sub => {
                                builder.sub(output, register(lhs), register(rhs))
                            }
                            tensor::BinaryOp::Mul => {
                                builder.mul(output, register(lhs), register(rhs))
                            }
                            tensor::BinaryOp::Div => {
                                builder.div(output, register(lhs), register(rhs))
                            }
                        },
                        RegionOpKind::Gt { lhs, rhs } => {
                            builder.gt(output, register(lhs), register(rhs))
                        }
                        RegionOpKind::Mask { values, condition } => {
                            builder.mask(output, register(values), register(condition))
                        }
                    }
                    registers.insert(operation.output, output);
                }
                for (index, output) in region.outputs.iter().enumerate() {
                    builder.store_global_indexed(
                        &format!("output_{index}"),
                        registers[&output.value],
                        linear_element.clone(),
                        (global_row.clone(), global_col.clone()),
                        output_layout,
                    );
                }
            } else {
                builder.store_global_predicated(
                    "C",
                    matmul_element,
                    global_row,
                    global_col,
                    output_layout,
                );
            }
        };
        for round in 0..tile_m * tile_n / threads {
            output(&mut builder, round);
        }

        builder.finish()
    }

    #[allow(dead_code)]
    fn lower_constant<D: TileDType>(
        dtype: DType,
        _data: std::sync::Arc<Vec<D>>,
        shape: &[usize],
    ) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("constant");
        builder.add_param("constant_data", dtype, true);
        builder.add_param("output", dtype, false);

        let total_elements: usize = shape.iter().product();
        let tile_const = builder.alloc_register(dtype, total_elements, 1);
        let tile_out = builder.alloc_register(dtype, total_elements, 1);

        builder.load_global_to_shared(tile_const, "constant_data", Expr::Const(0), Expr::Const(0));
        builder.add(tile_out, tile_const, tile_const);
        builder.store("output", tile_out, Expr::Const(0), Expr::Const(0));

        builder.finish()
    }

    #[allow(dead_code)]
    fn lower_input(dtype: DType, name: &'static str, shape: &[usize]) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel(&format!("input_{}", name));
        builder.add_param(name, dtype, true);
        builder.add_param("output", dtype, false);

        let total_elements: usize = shape.iter().product();
        let tile_in = builder.alloc_register(dtype, total_elements, 1);

        builder.load_global_to_shared(tile_in, name, Expr::Const(0), Expr::Const(0));
        builder.store("output", tile_in, Expr::Const(0), Expr::Const(0));

        builder.finish()
    }

    #[allow(dead_code)]
    fn lower_parameter<D: TileDType>(
        dtype: DType,
        _id: usize,
        _data: std::sync::Arc<crate::tensor::ParameterStorage<D>>,
        shape: &[usize],
    ) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("parameter");
        builder.add_param("param", dtype, true);
        builder.add_param("output", dtype, false);

        let total_elements: usize = shape.iter().product();
        let tile_param = builder.alloc_register(dtype, total_elements, 1);

        builder.load_global_to_shared(tile_param, "param", Expr::Const(0), Expr::Const(0));
        builder.store("output", tile_param, Expr::Const(0), Expr::Const(0));

        builder.finish()
    }

    #[allow(dead_code)]
    fn lower_unary(dtype: DType, op: tensor::UnaryOp, _shape: &[usize]) -> TileIR {
        let mut builder = TileIRBuilder::new();
        let kernel_name = match op {
            tensor::UnaryOp::Neg => "neg",
            tensor::UnaryOp::Exp => "exp",
            tensor::UnaryOp::Log => "log",
            tensor::UnaryOp::Relu => "relu",
        };
        builder.start_kernel(kernel_name);
        builder.add_param("input", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(_shape.iter().product());

        // Each thread processes one scalar element
        let tile_in = builder.alloc_register(dtype, 1, 1);
        let tile_out = builder.alloc_register(dtype, 1, 1);

        let global_tid = Self::global_tid();

        builder.load_global_to_shared(tile_in, "input", global_tid.clone(), Expr::Const(0));

        match op {
            tensor::UnaryOp::Neg => builder.neg(tile_out, tile_in),
            tensor::UnaryOp::Exp => builder.exp(tile_out, tile_in),
            tensor::UnaryOp::Log => builder.log(tile_out, tile_in),
            tensor::UnaryOp::Relu => builder.relu(tile_out, tile_in),
        }

        builder.store("output", tile_out, global_tid, Expr::Const(0));

        builder.finish()
    }

    #[allow(dead_code)]
    #[cfg(feature = "fusion")]
    fn lower_fused_unary(dtype: DType, ops: &[tensor::UnaryOp], _shape: &[usize]) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("fused_unary");
        builder.add_param("input", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(_shape.iter().product());

        // Each thread processes one scalar element
        // Allocate scalar registers (1 element per thread)
        let tile_in = builder.alloc_register(dtype, 1, 1);
        let mut current_tile = tile_in;

        let global_tid = Self::global_tid();

        builder.load_global_to_shared(tile_in, "input", global_tid.clone(), Expr::Const(0));

        // Apply each operation in sequence
        for op in ops.iter() {
            let next_tile = builder.alloc_register(dtype, 1, 1);

            match op {
                tensor::UnaryOp::Neg => builder.neg(next_tile, current_tile),
                tensor::UnaryOp::Exp => builder.exp(next_tile, current_tile),
                tensor::UnaryOp::Log => builder.log(next_tile, current_tile),
                tensor::UnaryOp::Relu => builder.relu(next_tile, current_tile),
            }

            current_tile = next_tile;
        }

        builder.store("output", current_tile, global_tid, Expr::Const(0));

        builder.finish()
    }

    #[allow(dead_code)]
    fn lower_binary(dtype: DType, op: tensor::BinaryOp, _shape: &[usize]) -> TileIR {
        let mut builder = TileIRBuilder::new();
        let kernel_name = match op {
            tensor::BinaryOp::Add => "add",
            tensor::BinaryOp::Sub => "sub",
            tensor::BinaryOp::Mul => "mul",
            tensor::BinaryOp::Div => "div",
        };
        builder.start_kernel(kernel_name);
        builder.add_param("a", dtype, true);
        builder.add_param("b", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(_shape.iter().product());

        // Each thread processes one scalar element
        let tile_a = builder.alloc_register(dtype, 1, 1);
        let tile_b = builder.alloc_register(dtype, 1, 1);
        let tile_out = builder.alloc_register(dtype, 1, 1);

        let global_tid = Self::global_tid();

        builder.load_global_to_shared(tile_a, "a", global_tid.clone(), Expr::Const(0));
        builder.load_global_to_shared(tile_b, "b", global_tid.clone(), Expr::Const(0));

        match op {
            tensor::BinaryOp::Add => builder.add(tile_out, tile_a, tile_b),
            tensor::BinaryOp::Sub => builder.sub(tile_out, tile_a, tile_b),
            tensor::BinaryOp::Mul => builder.mul(tile_out, tile_a, tile_b),
            tensor::BinaryOp::Div => builder.div(tile_out, tile_a, tile_b),
        }

        builder.store("output", tile_out, global_tid, Expr::Const(0));

        builder.finish()
    }

    fn lower_reindex(
        dtype: DType,
        input_shape: Vec<usize>,
        output_shape: &[usize],
        axes: Vec<usize>,
    ) -> TileIR {
        Self::lower_layout("reindex", dtype, output_shape, |dest| {
            permutation_load(dest, &input_shape, output_shape, &axes)
        })
    }

    fn lower_broadcast_axis(
        dtype: DType,
        axis: usize,
        input_shape: Vec<usize>,
        output_shape: &[usize],
    ) -> TileIR {
        Self::lower_layout("broadcast_axis", dtype, output_shape, |dest| {
            broadcast_load(dest, &input_shape, output_shape, axis)
        })
    }

    // Express standalone copies as ordinary indexed loads. This exposes the
    // address to the same strength reduction and sharing as fused view reads.
    fn lower_layout(
        name: &str,
        dtype: DType,
        shape: &[usize],
        load: impl FnOnce(TileVar) -> Stmt,
    ) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel(name);
        builder.add_param("input", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(shape.iter().product());
        let value = builder.alloc_register(dtype, 1, 1);
        let linear = Self::global_tid();
        builder.extend_body([load(value)]);
        builder.store("output", value, linear, Expr::Const(0));
        builder.finish()
    }

    #[allow(dead_code)]
    fn lower_reduce_axis(
        dtype: DType,
        op: tensor::ReduceOp,
        axis: usize,
        input_shape: Vec<usize>,
        output_shape: &[usize],
    ) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("reduce_axis");
        builder.add_param("input", dtype, true);
        builder.add_param("output", dtype, false);

        let total_elements: usize = output_shape.iter().product();
        builder.bounds_check(total_elements);
        let tile_in = builder.alloc_register(dtype, 1, 1);
        // Reductions use an f32 accumulator and narrow only at the output boundary.
        let tile_out = builder.alloc_register(DType::F32, 1, 1);

        // Don't load here - ReduceAxis will load directly from global memory
        // Each thread handles one output element

        builder.reduce_axis(
            tile_out,
            tile_in,
            op,
            axis,
            input_shape,
            output_shape.to_vec(),
        );

        // Each thread writes its result using its thread index
        let offset = Self::global_tid();
        builder.store("output", tile_out, offset, Expr::Const(0));

        builder.finish()
    }

    #[allow(dead_code)]
    fn lower_gt(dtype: DType, shape: &[usize]) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("gt");
        builder.add_param("a", dtype, true);
        builder.add_param("b", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(shape.iter().product());

        let tile_a = builder.alloc_register(dtype, 1, 1);
        let tile_b = builder.alloc_register(dtype, 1, 1);
        let tile_out = builder.alloc_register(dtype, 1, 1);

        // Each thread processes one element using thread index
        let offset = Self::global_tid();
        builder.load_global_to_shared(tile_a, "a", offset.clone(), Expr::Const(0));
        builder.load_global_to_shared(tile_b, "b", offset.clone(), Expr::Const(0));
        builder.gt(tile_out, tile_a, tile_b);
        builder.store("output", tile_out, offset, Expr::Const(0));

        builder.finish()
    }

    #[allow(dead_code)]
    fn lower_mask(dtype: DType, shape: &[usize]) -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("mask");
        builder.add_param("values", dtype, true);
        builder.add_param("condition", dtype, true);
        builder.add_param("output", dtype, false);
        builder.bounds_check(shape.iter().product());

        let tile_values = builder.alloc_register(dtype, 1, 1);
        let tile_cond = builder.alloc_register(dtype, 1, 1);
        let tile_out = builder.alloc_register(dtype, 1, 1);

        // Each thread processes one element using thread index
        let offset = Self::global_tid();
        builder.load_global_to_shared(tile_values, "values", offset.clone(), Expr::Const(0));
        builder.load_global_to_shared(tile_cond, "condition", offset.clone(), Expr::Const(0));
        builder.mask(tile_out, tile_values, tile_cond);
        builder.store("output", tile_out, offset, Expr::Const(0));

        builder.finish()
    }

    fn lower_view() -> TileIR {
        let mut builder = TileIRBuilder::new();
        builder.start_kernel("contiguous_view");
        builder.finish()
    }

    fn global_tid() -> Expr {
        Expr::Add(
            Box::new(Expr::Mul(
                Box::new(Expr::BlockIdx(Dim::X)),
                Box::new(Expr::BlockDim(Dim::X)),
            )),
            Box::new(Expr::ThreadIdx(Dim::X)),
        )
    }
}

/// Canonical load for a permuted contiguous input, indexed by global thread ID.
pub fn permutation_load(dest: TileVar, input: &[usize], output: &[usize], axes: &[usize]) -> Stmt {
    let strides = layout_strides(input);
    layout_load(dest, output, axes.iter().map(|&axis| strides[axis]))
}

/// A broadcast is an indexed load with a zero stride on the repeated axis.
pub fn broadcast_load(dest: TileVar, input: &[usize], output: &[usize], axis: usize) -> Stmt {
    let mut strides = layout_strides(input);
    strides[axis] = 0;
    layout_load(dest, output, strides)
}

fn layout_load(dest: TileVar, shape: &[usize], strides: impl IntoIterator<Item = usize>) -> Stmt {
    Stmt::Load {
        dest,
        src_param: "input".into(),
        row_offset: layout_offset(shape, strides, &TileGraph::global_tid()),
        col_offset: Expr::Const(0),
    }
}

fn layout_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for axis in (1..shape.len()).rev() {
        strides[axis - 1] = strides[axis] * shape[axis];
    }
    strides
}

/// Decode contiguous runs once. A zero input stride repeats the same source
/// element and separates the runs on either side of a broadcast.
fn layout_offset(shape: &[usize], strides: impl IntoIterator<Item = usize>, linear: &Expr) -> Expr {
    let elements: usize = shape.iter().product();
    if elements == 0 {
        return Expr::Const(0);
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&extent, stride) in shape.iter().zip(strides) {
        if extent == 1 {
            continue;
        }
        if let Some((length, step)) = runs.last_mut()
            && *step == stride * extent
        {
            *length *= extent;
            *step = stride;
        } else {
            runs.push((extent, stride));
        }
    }
    let mut offset = Expr::Const(0);
    let mut span = elements;
    for (extent, stride) in runs {
        let outermost = span == elements;
        span /= extent;
        if stride == 0 {
            continue;
        }
        let mut coordinate = Expr::FloorDiv(Box::new(linear.clone()), span);
        // The kernel bounds check already limits the outermost coordinate.
        if !outermost {
            coordinate = Expr::Mod(Box::new(coordinate), extent);
        }
        offset = offset + coordinate * stride;
    }
    offset
}

fn with_k_tile(expr: &Expr, k_tile: &Expr) -> Expr {
    match expr {
        Expr::Var(name) if name == "k_tile" => k_tile.clone(),
        Expr::Add(a, b) => with_k_tile(a, k_tile) + with_k_tile(b, k_tile),
        Expr::Sub(a, b) => Expr::Sub(
            Box::new(with_k_tile(a, k_tile)),
            Box::new(with_k_tile(b, k_tile)),
        ),
        Expr::Mul(a, b) => Expr::Mul(
            Box::new(with_k_tile(a, k_tile)),
            Box::new(with_k_tile(b, k_tile)),
        ),
        Expr::FloorDiv(a, n) => Expr::FloorDiv(Box::new(with_k_tile(a, k_tile)), *n),
        Expr::Mod(a, n) => Expr::Mod(Box::new(with_k_tile(a, k_tile)), *n),
        Expr::ShiftRight(a, n) => Expr::ShiftRight(Box::new(with_k_tile(a, k_tile)), *n),
        Expr::BitAnd(a, n) => Expr::BitAnd(Box::new(with_k_tile(a, k_tile)), *n),
        _ => expr.clone(),
    }
}

fn staging_coordinates(transposed: bool) -> (Expr, Expr) {
    if transposed {
        (Expr::ThreadIdx(Dim::X), Expr::ThreadIdx(Dim::Y))
    } else {
        (Expr::ThreadIdx(Dim::Y), Expr::ThreadIdx(Dim::X))
    }
}

// Expanded schedules traverse each shared tile in complete, disjoint rounds.
// Swapping the decoding order keeps logical transposes coalesced even for rectangular tiles.
fn operand_staging_coordinates(
    schedule: MatMulSchedule,
    lhs: bool,
    transposed: bool,
    round: usize,
) -> (Expr, Expr) {
    let (rows, cols) = if lhs {
        (schedule.block_tile.m, schedule.block_tile.k)
    } else {
        (schedule.block_tile.k, schedule.block_tile.n)
    };
    let group = schedule.copy_group(lhs);
    if group > 1 {
        let index = Expr::Const((round * schedule.thread_count()) as i64)
            + Expr::ThreadIdx(Dim::Y) * schedule.block_threads.0 as usize
            + Expr::ThreadIdx(Dim::X);
        let physical = if lhs {
            schedule.operand_layouts.0
        } else {
            schedule.operand_layouts.1
        };
        return if physical.column_major {
            (
                Expr::Mod(Box::new(index.clone()), rows / group) * group,
                Expr::FloorDiv(Box::new(index), rows / group),
            )
        } else {
            (
                Expr::FloorDiv(Box::new(index.clone()), cols / group),
                Expr::Mod(Box::new(index), cols / group) * group,
            )
        };
    }
    tile_thread_coordinates(schedule, rows, cols, transposed, round)
}

fn tile_thread_coordinates(
    schedule: MatMulSchedule,
    rows: usize,
    cols: usize,
    transposed: bool,
    round: usize,
) -> (Expr, Expr) {
    if schedule.block_threads == (16, 16, 1) && rows == 16 && cols == 16 {
        return staging_coordinates(transposed);
    }
    let width = if transposed { rows } else { cols };
    if width == schedule.block_threads.0 as usize {
        let row = Expr::ThreadIdx(Dim::Y)
            + Expr::Const((round * schedule.block_threads.1 as usize) as i64);
        let col = Expr::ThreadIdx(Dim::X);
        return if transposed { (col, row) } else { (row, col) };
    }
    let index = Expr::Const((round * schedule.thread_count()) as i64)
        + Expr::ThreadIdx(Dim::Y) * schedule.block_threads.0 as usize
        + Expr::ThreadIdx(Dim::X);
    if transposed {
        (
            Expr::Mod(Box::new(index.clone()), rows),
            Expr::FloorDiv(Box::new(index), rows),
        )
    } else {
        (
            Expr::FloorDiv(Box::new(index.clone()), cols),
            Expr::Mod(Box::new(index), cols),
        )
    }
}

// Choose which matrix coordinate varies across adjacent staging threads. This
// changes only the tile traversal, not its contents or MMA layout.
// Unit steps also handle a transpose composed with reshape/permutation maps.
fn stage_rows_contiguously(input: &RegionInput) -> Result<bool> {
    let rank = input.tensor.shape.len();
    if rank < 2 || input.tensor.shape[rank - 2] < 2 || input.tensor.shape[rank - 1] < 2 {
        return Ok(false);
    }
    let offset = |iteration: &[usize]| -> Result<usize> {
        input
            .tensor
            .source_index(iteration)?
            .iter()
            .zip(&input.source_shape)
            .try_fold(0usize, |offset, (&coordinate, &extent)| {
                offset
                    .checked_mul(extent)
                    .and_then(|offset| offset.checked_add(coordinate))
                    .ok_or_else(|| anyhow!("operand storage offset overflows usize"))
            })
    };
    let mut coordinate = vec![0; rank];
    let base = offset(&coordinate)?;
    coordinate[rank - 2] = 1;
    let row = offset(&coordinate)?.checked_sub(base);
    coordinate[rank - 2] = 0;
    coordinate[rank - 1] = 1;
    let col = offset(&coordinate)?.checked_sub(base);
    Ok(row == Some(1) && col.is_some_and(|stride| stride > 1))
}

fn matmul_operand_coordinates(
    schedule: MatMulSchedule,
    staging: (bool, bool),
    round: usize,
) -> ((Expr, Expr), (Expr, Expr)) {
    let (a_local_row, a_local_col) = operand_staging_coordinates(schedule, true, staging.0, round);
    let (b_local_row, b_local_col) = operand_staging_coordinates(schedule, false, staging.1, round);
    let (block_row, block_col) = matmul_block_coordinates(schedule);
    let a_row = block_row * schedule.block_tile.m + a_local_row;
    let a_col = Expr::Var("k_tile".into()) * schedule.block_tile.k + a_local_col;
    let b_row = Expr::Var("k_tile".into()) * schedule.block_tile.k + b_local_row;
    let b_col = block_col * schedule.block_tile.n + b_local_col;
    ((a_row, a_col), (b_row, b_col))
}

// Keep physical launch dimensions unchanged. CUDA visits X before Y;
// reinterpret the linear task as groups of M tiles before advancing N.
// A power-of-two group dividing M avoids dynamic final-group selection.
fn matmul_block_coordinates(schedule: MatMulSchedule) -> (Expr, Expr) {
    let cols = schedule.logical_shape.n.div_ceil(schedule.block_tile.n);
    let group = schedule.effective_grid_group_m();
    if group <= 1 || cols == 0 {
        return (Expr::BlockIdx(Dim::Y), Expr::BlockIdx(Dim::X));
    }
    let task = Expr::BlockIdx(Dim::Y) * cols + Expr::BlockIdx(Dim::X);
    let group_work = group * cols;
    let row = Expr::FloorDiv(Box::new(task.clone()), group_work) * group
        + Expr::Mod(Box::new(task.clone()), group);
    let col = Expr::FloorDiv(Box::new(Expr::Mod(Box::new(task), group_work)), group);
    (row, col)
}

/// Decode the output batch coordinate and drop broadcast dimensions before
/// computing an operand's contiguous matrix offset.
fn batch_element_offset(output_batch: &[usize], input_shape: &[usize]) -> Expr {
    // General index normalization and invariant binding happen after scheduling.
    let input_batch = &input_shape[..input_shape.len() - 2];
    let padding = output_batch.len() - input_batch.len();
    let mut offset = Expr::Const(0);
    let mut output_stride = 1;
    let mut input_stride = input_shape[input_shape.len() - 2] * input_shape[input_shape.len() - 1];
    for dimension in (0..output_batch.len()).rev() {
        if dimension >= padding {
            let extent = input_batch[dimension - padding];
            if extent != 1 {
                let coordinate = Expr::Mod(
                    Box::new(Expr::FloorDiv(
                        Box::new(Expr::BlockIdx(Dim::Z)),
                        output_stride,
                    )),
                    output_batch[dimension],
                );
                offset = offset + coordinate * input_stride;
            }
            input_stride *= extent;
        }
        output_stride *= output_batch[dimension];
    }
    offset
}

#[cfg(test)]
mod matmul_shared_reuse_tests {
    use super::*;
    use crate::tile::{MatMulPipeline, MatMulResources, MatMulSharedLayout, SharedLayout, Stmt};

    #[test]
    fn gemm_shared_arena_views_follow_mainloop_retirement() {
        let caps = MatMulCapabilities {
            tf32: true,
            f16: true,
            bf16: true,
        };
        let resources = MatMulResources {
            shared_bytes_per_sm: 100 * 1024,
            ..MatMulResources::default()
        };
        for (dtype, precision, m) in [
            (DType::BF16, MatMulPrecision::NativeHalf, 2049),
            (DType::F16, MatMulPrecision::NativeHalf, 257),
            (DType::F32, MatMulPrecision::Tf32x3, 257),
            (DType::F32, MatMulPrecision::StrictF32, 257),
        ] {
            for k in [0, 65, 128] {
                for column_major in [(false, false), (true, false), (false, true), (true, true)] {
                    for layout in [
                        MatMulSharedLayout::Contiguous,
                        MatMulSharedLayout::Padded,
                        MatMulSharedLayout::Swizzled,
                    ] {
                        for pipeline in
                            [MatMulPipeline::Synchronous, MatMulPipeline::DoubleBuffered]
                        {
                            let base = MatMulSchedule::select_with_resources(
                                m, 259, k, dtype, caps, precision, resources,
                            )
                            .with_operand_orientations(layout, column_major, resources)
                            .unwrap()
                            .with_pipeline(pipeline, true, true, resources);
                            let reused = base.with_shared_memory_reuse(true);
                            for schedule in [base, reused] {
                                let ir = TileGraph::lower_matmul_impl(
                                    m,
                                    259,
                                    k,
                                    schedule,
                                    None,
                                    None,
                                    (false, false),
                                );
                                ir.validate_layouts().unwrap();
                                assert_eq!(ir.shared_mem_bytes, schedule.shared_mem_bytes());
                                if !schedule.reuse_shared_memory {
                                    assert!(
                                        !ir.body
                                            .stmts
                                            .iter()
                                            .any(|s| matches!(s, Stmt::AllocSharedArena { .. }))
                                    );
                                    continue;
                                }
                                assert!(ir.shared_mem_bytes < base.shared_mem_bytes());
                                let loop_index = ir
                                    .body
                                    .stmts
                                    .iter()
                                    .position(|s| matches!(s, Stmt::ForLoop { .. }))
                                    .unwrap();
                                let exchange_index = ir
                                    .body
                                    .stmts
                                    .iter()
                                    .position(|s| matches!(s, Stmt::ConvertLayout { .. }))
                                    .unwrap();
                                assert!(exchange_index > loop_index);
                                // The F32 view is declared only after the phase boundary.
                                let Stmt::ViewSharedArena {
                                    dtype: DType::F32,
                                    byte_offset: 0,
                                    ..
                                } = ir.body.stmts[exchange_index - 1]
                                else {
                                    panic!("exchange must use the delayed F32 arena view");
                                };
                                if schedule.pipeline_stages == 2 {
                                    assert!(matches!(
                                        ir.body.stmts[exchange_index - 2],
                                        Stmt::Barrier
                                    ));
                                    assert!(matches!(
                                        ir.body.stmts[exchange_index - 3],
                                        Stmt::AsyncWait
                                    ));
                                } else {
                                    let Stmt::ForLoop { body, .. } = &ir.body.stmts[loop_index]
                                    else {
                                        unreachable!()
                                    };
                                    assert!(matches!(body.stmts.last(), Some(Stmt::Barrier)));
                                }
                                let mut ranges = ir.body.stmts[..loop_index]
                                    .iter()
                                    .filter_map(|s| {
                                        if let Stmt::ViewSharedArena {
                                            byte_offset,
                                            dtype,
                                            layout,
                                            rows,
                                            cols,
                                            ..
                                        } = s
                                        {
                                            Some((
                                                *byte_offset,
                                                byte_offset
                                                    + layout.allocation_bytes(*rows, *cols, *dtype),
                                            ))
                                        } else {
                                            None
                                        }
                                    })
                                    .collect::<Vec<_>>();
                                ranges.sort_unstable();
                                assert!(ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0));
                                assert!(ranges.iter().all(|range| range.1 <= ir.shared_mem_bytes));
                            }
                        }
                    }
                }
            }
        }
        // A forced tensor-core zero-K schedule has no operand accesses, even
        // though ordinary dispatch correctly chooses scalar for this case.
        let mut schedule = MatMulSchedule::select(32, 32, 128, caps, MatMulPrecision::AllowTf32)
            .with_shared_memory_reuse(true);
        schedule.logical_shape.k = 0;
        let ir = TileGraph::lower_matmul_impl(32, 32, 0, schedule, None, None, (false, false));
        ir.validate_layouts().unwrap();
        let tile = schedule.block_tile;
        assert_eq!(
            ir.shared_mem_bytes,
            SharedLayout::row_major(tile.n)
                .allocation_bytes(tile.m, tile.n, DType::F32)
                .max(2048)
        );
    }
}

#[cfg(test)]
mod matmul_grid_tests {
    use super::*;
    use std::collections::HashSet;

    fn index(expr: &Expr, x: usize, y: usize) -> u64 {
        match expr {
            Expr::Const(n) => *n as u64,
            Expr::BlockIdx(Dim::X) => x as u64,
            Expr::BlockIdx(Dim::Y) => y as u64,
            Expr::Add(a, b) => index(a, x, y).wrapping_add(index(b, x, y)),
            Expr::Sub(a, b) => index(a, x, y).wrapping_sub(index(b, x, y)),
            Expr::Mul(a, b) => index(a, x, y).wrapping_mul(index(b, x, y)),
            Expr::FloorDiv(a, d) => index(a, x, y) / *d as u64,
            Expr::Mod(a, d) => index(a, x, y) % *d as u64,
            _ => panic!("unexpected grid expression"),
        }
    }

    #[test]
    fn grouped_matmul_grid_is_a_permutation_including_partial_groups() {
        for rows in 1..40 {
            for cols in 1..14 {
                for group in [1, 2, 4, 8, 16, 32] {
                    let mut schedule = MatMulSchedule::select(
                        rows * 16 - 3,
                        cols * 16 - 5,
                        17,
                        MatMulCapabilities {
                            tf32: false,
                            f16: false,
                            bf16: false,
                        },
                        MatMulPrecision::StrictF32,
                    )
                    .with_grid_group_m(group)
                    .unwrap();
                    schedule.block_tile.m = 16;
                    schedule.block_tile.n = 16;
                    let (r, c) = matmul_block_coordinates(schedule);
                    let mut seen = HashSet::new();
                    for y in 0..rows {
                        for x in 0..cols {
                            let coordinate = (index(&r, x, y), index(&c, x, y));
                            assert!(
                                coordinate.0 < rows as u64 && coordinate.1 < cols as u64,
                                "{rows}x{cols},group={group}: {coordinate:?}"
                            );
                            assert!(seen.insert(coordinate));
                        }
                    }
                    assert_eq!(seen.len(), rows * cols);
                    if schedule.effective_grid_group_m() > 1 && rows > 1 && cols > 1 {
                        assert_eq!((index(&r, 1, 0), index(&c, 1, 0)), (1, 0));
                    }
                }
            }
        }
    }

    #[test]
    fn grouped_matmul_grid_rejects_unbounded_or_zero_groups() {
        for group in [0, 3, 6, 31, 33, 64, usize::MAX] {
            assert!(MatMulSchedule::validate_grid_group_m(group).is_err());
        }
    }
}
