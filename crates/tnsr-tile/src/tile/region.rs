use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};

use crate::graph::{NodeIndex, TensorGraph, TensorGraphNode};
use crate::tensor::{BinaryOp, Shape, UnaryOp};

use super::index_egraph::normalize_map_in_domain;
use super::{DType, Dim, Expr, IndexExpr, IndexMap, TileIR, TileIRBuilder, TileVar, VirtualTensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionValue(pub usize);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionInput {
    pub node: NodeIndex,
    pub value: RegionValue,
    pub tensor: VirtualTensor,
    pub source_shape: Shape,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionOutput {
    pub node: NodeIndex,
    pub value: RegionValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionOpKind {
    Unary {
        op: UnaryOp,
        input: RegionValue,
    },
    Binary {
        op: BinaryOp,
        lhs: RegionValue,
        rhs: RegionValue,
    },
    Gt {
        lhs: RegionValue,
        rhs: RegionValue,
    },
    Mask {
        values: RegionValue,
        condition: RegionValue,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionOp {
    pub node: NodeIndex,
    pub output: RegionValue,
    pub kind: RegionOpKind,
}

/// Backend-independent scalar SSA for one same-shape pointwise region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionRegion {
    pub members: Vec<NodeIndex>,
    pub inputs: Vec<RegionInput>,
    pub outputs: Vec<RegionOutput>,
    pub operations: Vec<RegionOp>,
    pub shape: Shape,
}

impl FusionRegion {
    pub fn from_graph<D: crate::tile::TileDType, G>(
        graph: &TensorGraph<D, G>,
        members: Vec<NodeIndex>,
        output_nodes: Vec<NodeIndex>,
    ) -> Result<Self> {
        let first = members.first().context("fusion region has no members")?;
        let shape = graph[*first].shape().clone();
        let member_set: HashSet<_> = members.iter().copied().collect();
        let mut seen = HashSet::new();
        let mut order = Vec::with_capacity(members.len());
        for member in members {
            for input in graph.inputs(member) {
                if !member_set.contains(&input) && seen.insert(input) {
                    order.push((input, true));
                }
            }
            order.push((member, false));
        }
        anyhow::ensure!(
            output_nodes.iter().all(|n| member_set.contains(n)),
            "fusion output is not a region member"
        );
        Self::from_order(graph, shape, order, &output_nodes)
    }

    /// Allocate SSA values in the requested order, including loads. A source
    /// can be any node already available at the region boundary.
    pub(super) fn from_order<D: crate::tile::TileDType, G>(
        graph: &TensorGraph<D, G>,
        shape: Shape,
        order: Vec<(NodeIndex, bool)>,
        output_nodes: &[NodeIndex],
    ) -> Result<Self> {
        let mut members = Vec::new();
        let mut values = HashMap::with_capacity(order.len());
        let mut inputs = Vec::new();
        let mut operations = Vec::new();
        for (node, source) in order {
            anyhow::ensure!(
                graph[node].shape() == &shape,
                "pointwise fusion region contains mismatched shapes"
            );
            let value = RegionValue(values.len());
            if source {
                inputs.push(RegionInput {
                    node,
                    value,
                    tensor: VirtualTensor::identity(node, shape.clone(), D::TILE_DTYPE),
                    source_shape: shape.clone(),
                });
            } else {
                let args = graph.inputs(node);
                let get = |n| {
                    values
                        .get(n)
                        .copied()
                        .context("fusion operand is unavailable")
                };
                let kind = match (&graph[node], args.as_slice()) {
                    (TensorGraphNode::Unary { op, .. }, [a]) => RegionOpKind::Unary {
                        op: *op,
                        input: get(a)?,
                    },
                    (TensorGraphNode::Binary { op, .. }, [a, b]) => RegionOpKind::Binary {
                        op: *op,
                        lhs: get(a)?,
                        rhs: get(b)?,
                    },
                    (TensorGraphNode::Gt { .. }, [a, b]) => RegionOpKind::Gt {
                        lhs: get(a)?,
                        rhs: get(b)?,
                    },
                    (TensorGraphNode::Mask { .. }, [a, b]) => RegionOpKind::Mask {
                        values: get(a)?,
                        condition: get(b)?,
                    },
                    _ => anyhow::bail!(
                        "{} is not a valid pointwise region operation",
                        graph[node].name()
                    ),
                };
                members.push(node);
                operations.push(RegionOp {
                    node,
                    output: value,
                    kind,
                });
            }
            anyhow::ensure!(
                values.insert(node, value).is_none(),
                "duplicate fusion node"
            );
        }
        let outputs = output_nodes
            .iter()
            .map(|&node| {
                Ok(RegionOutput {
                    node,
                    value: *values.get(&node).context("fusion output missing")?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            members,
            inputs,
            outputs,
            operations,
            shape,
        })
    }

    pub fn lower_to_tile_ir(&self, region_id: usize) -> Result<TileIR> {
        let extent = self.shape.iter().try_fold(1usize, |count, &dimension| {
            count
                .checked_mul(dimension)
                .context("fusion region element count overflowed usize")
        })?;
        let mut builder = TileIRBuilder::new();
        builder.start_kernel(&format!("pointwise_region_{region_id}"));
        for index in 0..self.inputs.len() {
            builder.add_param(
                &format!("input_{index}"),
                self.inputs[index].tensor.dtype,
                true,
            );
        }
        for index in 0..self.outputs.len() {
            builder.add_param(
                &format!("output_{index}"),
                self.inputs[0].tensor.dtype,
                false,
            );
        }
        builder.bounds_check(extent);
        let thread_index = Expr::Add(
            Box::new(Expr::Mul(
                Box::new(Expr::BlockIdx(Dim::X)),
                Box::new(Expr::BlockDim(Dim::X)),
            )),
            Box::new(Expr::ThreadIdx(Dim::X)),
        );
        let mut registers = HashMap::new();
        for (index, input) in self.inputs.iter().enumerate() {
            let register = builder.alloc_register(DType::F32, 1, 1);
            let element_index = input_element_index(input, &self.shape, &thread_index)?;
            builder.load_global_to_shared(
                register,
                &format!("input_{index}"),
                element_index,
                Expr::Const(0),
            );
            registers.insert(input.value, register);
        }
        for operation in &self.operations {
            let output = builder.alloc_register(DType::F32, 1, 1);
            let register = |value: RegionValue| -> Result<TileVar> {
                registers
                    .get(&value)
                    .copied()
                    .context("fusion region SSA value is unavailable")
            };
            match operation.kind {
                RegionOpKind::Unary { op, input } => match op {
                    UnaryOp::Neg => builder.neg(output, register(input)?),
                    UnaryOp::Exp => builder.exp(output, register(input)?),
                    UnaryOp::Log => builder.log(output, register(input)?),
                    UnaryOp::Relu => builder.relu(output, register(input)?),
                },
                RegionOpKind::Binary { op, lhs, rhs } => match op {
                    BinaryOp::Add => builder.add(output, register(lhs)?, register(rhs)?),
                    BinaryOp::Sub => builder.sub(output, register(lhs)?, register(rhs)?),
                    BinaryOp::Mul => builder.mul(output, register(lhs)?, register(rhs)?),
                    BinaryOp::Div => builder.div(output, register(lhs)?, register(rhs)?),
                },
                RegionOpKind::Gt { lhs, rhs } => builder.gt(output, register(lhs)?, register(rhs)?),
                RegionOpKind::Mask { values, condition } => {
                    builder.mask(output, register(values)?, register(condition)?)
                }
            }
            registers.insert(operation.output, output);
        }
        for (index, output) in self.outputs.iter().enumerate() {
            builder.store(
                &format!("output_{index}"),
                registers[&output.value],
                thread_index.clone(),
                Expr::Const(0),
            );
        }
        Ok(builder.finish())
    }
}

pub fn input_element_index(
    input: &RegionInput,
    output_shape: &[usize],
    linear: &Expr,
) -> Result<Expr> {
    anyhow::ensure!(
        input.tensor.predicate.is_none(),
        "predicated region inputs are not yet supported"
    );
    if input.tensor.shape == input.source_shape
        && input.tensor.access == IndexMap::identity(input.tensor.shape.len())
    {
        return Ok(linear.clone());
    }
    anyhow::ensure!(
        input.tensor.shape == output_shape,
        "virtual region input shape does not match its iteration domain"
    );
    anyhow::ensure!(
        input.tensor.access.results.len() == input.source_shape.len(),
        "virtual region input access rank does not match source storage"
    );
    let output_strides = row_major_strides(output_shape)?;
    let iterations: Vec<_> = output_shape
        .iter()
        .zip(output_strides)
        .map(|(&extent, stride)| {
            Expr::Mod(
                Box::new(Expr::FloorDiv(Box::new(linear.clone()), stride.max(1))),
                extent.max(1),
            )
        })
        .collect();
    input_coordinate_index(input, &iterations)
}

/// Compose logical coordinates with the source map without flattening and decoding
/// them again. Matmul already has row, column, and broadcast batch coordinates.
pub(crate) fn input_coordinate_index(input: &RegionInput, iterations: &[Expr]) -> Result<Expr> {
    anyhow::ensure!(
        input.tensor.predicate.is_none(),
        "predicated region inputs are not yet supported"
    );
    anyhow::ensure!(
        iterations.len() == input.tensor.shape.len(),
        "logical input coordinate rank mismatch"
    );
    anyhow::ensure!(
        input.tensor.access.results.len() == input.source_shape.len(),
        "logical input map rank mismatch"
    );
    let source_strides = row_major_strides(&input.source_shape)?;
    input
        .tensor
        .access
        .results
        .iter()
        .zip(source_strides)
        .try_fold(Expr::Const(0), |offset, (coordinate, stride)| {
            let coordinate = normalize_map_in_domain(coordinate.clone(), &input.tensor.shape)?;
            Ok(Expr::Add(
                Box::new(offset),
                Box::new(Expr::Mul(
                    Box::new(lower_index_expr(&coordinate, iterations)?),
                    Box::new(Expr::Const(
                        i64::try_from(stride)
                            .context("virtual region input stride does not fit in i64")?,
                    )),
                )),
            ))
        })
}

pub(crate) fn lower_index_expr(expression: &IndexExpr, iterations: &[Expr]) -> Result<Expr> {
    match expression {
        IndexExpr::IterDim(dimension) => iterations
            .get(*dimension)
            .cloned()
            .with_context(|| format!("virtual access dimension {dimension} is unavailable")),
        IndexExpr::Symbol(symbol) => {
            anyhow::bail!("symbolic virtual access {symbol} is not yet supported")
        }
        IndexExpr::Const(value) => {
            anyhow::ensure!(*value >= 0, "virtual access contains a negative constant");
            Ok(Expr::Const(*value))
        }
        IndexExpr::Add(lhs, rhs) => Ok(Expr::Add(
            Box::new(lower_index_expr(lhs, iterations)?),
            Box::new(lower_index_expr(rhs, iterations)?),
        )),
        IndexExpr::Sub(lhs, rhs) => Ok(Expr::Sub(
            Box::new(lower_index_expr(lhs, iterations)?),
            Box::new(lower_index_expr(rhs, iterations)?),
        )),
        IndexExpr::Mul(lhs, rhs) => Ok(Expr::Mul(
            Box::new(lower_index_expr(lhs, iterations)?),
            Box::new(lower_index_expr(rhs, iterations)?),
        )),
        IndexExpr::FloorDiv(value, divisor) => {
            anyhow::ensure!(*divisor > 0, "virtual access divisor must be positive");
            Ok(Expr::FloorDiv(
                Box::new(lower_index_expr(value, iterations)?),
                usize::try_from(*divisor).context("virtual access divisor does not fit usize")?,
            ))
        }
        IndexExpr::Mod(value, modulus) => {
            anyhow::ensure!(*modulus > 0, "virtual access modulus must be positive");
            Ok(Expr::Mod(
                Box::new(lower_index_expr(value, iterations)?),
                usize::try_from(*modulus).context("virtual access modulus does not fit usize")?,
            ))
        }
    }
}

fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>> {
    let mut stride = 1usize;
    let mut strides = vec![0; shape.len()];
    for (dimension, &extent) in shape.iter().enumerate().rev() {
        strides[dimension] = stride;
        stride = stride
            .checked_mul(extent)
            .context("virtual region input stride overflowed usize")?;
    }
    Ok(strides)
}
