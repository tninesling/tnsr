//! Extract a contiguous FP32 pointwise graph between caller-specified
//! boundaries. Input and output positions are ABI slots, independent of
//! the graph's construction order or which inputs the slice actually uses.
use super::{
    Block, DType, Dim, Expr, FusionRegion, KernelParam, RegionOp, RegionOpKind, ScalarBinaryOp,
    ScalarBuilder, ScalarExpr, ScalarMemory, Stmt, TileIR, TileVar,
};
use crate::graph::{NodeIndex, TensorGraph, TensorGraphNode as Node, mixed::value_dtypes};
use crate::tensor::ValueDType;
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
enum Source {
    Slot(usize),
    Literal(f32),
}

#[derive(Clone, Debug)]
pub struct F32Pointwise {
    region: FusionRegion,
    sources: Vec<Source>,
    input_count: usize,
}

impl F32Pointwise {
    /// Stop at explicit inputs, including saved intermediate activations.
    /// Only scalar literals can be broadcast implicitly. Every other operand
    /// is an ordinary FP32 buffer of the region's shape.
    pub fn extract<G>(
        graph: &TensorGraph<f32, G>,
        inputs: &[NodeIndex],
        outputs: &[NodeIndex],
    ) -> Result<Self> {
        let node = |n| graph.graph.node_weight(n).context("unknown pointwise node");
        let shape = node(
            *outputs
                .first()
                .context("pointwise region requires outputs")?,
        )?
        .shape()
        .clone();
        extent(&shape)?;
        let dtypes = value_dtypes(graph);
        let mut slots = HashMap::new();
        for (i, &n) in inputs.iter().enumerate() {
            let input = node(n)?;
            ensure!(
                input.shape() == &shape
                    && !matches!(input, Node::IndexSource { .. })
                    && dtypes.get(&n) != Some(&ValueDType::BF16),
                "expected same-shape FP32 input at slot {i}"
            );
            ensure!(slots.insert(n, i).is_none(), "duplicate pointwise input");
        }

        let mut seen = HashSet::new();
        let mut order = Vec::new();
        let mut sources = Vec::new();
        // Operand-first postorder keeps the primitive arithmetic order and
        // shared subexpressions, without recursing through long chains.
        let mut stack: Vec<_> = outputs.iter().rev().map(|&n| (n, false)).collect();
        while let Some((n, emit)) = stack.pop() {
            if emit {
                order.push((n, false));
            } else if seen.insert(n) {
                let source = match slots.get(&n) {
                    Some(&i) => Source::Slot(i),
                    None if matches!(
                        node(n)?,
                        Node::Constant { .. } | Node::Reshape { .. } | Node::BroadcastAxis { .. }
                    ) =>
                    {
                        let mut origin = n;
                        while matches!(
                            graph[origin],
                            Node::Reshape { .. } | Node::BroadcastAxis { .. }
                        ) {
                            let [parent] = graph.inputs(origin)[..] else {
                                anyhow::bail!("invalid scalar view")
                            };
                            ensure!(
                                !slots.contains_key(&parent),
                                "cannot inline a bound view source"
                            );
                            origin = parent;
                        }
                        let Node::Constant { data, .. } = &graph[origin] else {
                            anyhow::bail!("only literal views are supported")
                        };
                        ensure!(data.len() == 1, "expected a scalar constant");
                        Source::Literal(data[0])
                    }
                    None => {
                        stack.push((n, true));
                        stack.extend(graph.inputs(n).into_iter().rev().map(|n| (n, false)));
                        continue;
                    }
                };
                sources.push(source);
                order.push((n, true));
            }
        }
        let region = FusionRegion::from_order(graph, shape, order, outputs)?;
        Ok(Self {
            region,
            sources,
            input_count: inputs.len(),
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.region.shape
    }

    pub fn operations(&self) -> &[RegionOp] {
        &self.region.operations
    }

    /// Unique nonliteral inputs in load order.
    pub fn used_inputs(&self) -> impl Iterator<Item = NodeIndex> + '_ {
        self.region
            .inputs
            .iter()
            .zip(&self.sources)
            .filter_map(|(input, source)| matches!(source, Source::Slot(_)).then_some(input.node))
    }

    /// Number of scalar values including literal constants and loads.
    pub fn operation_count(&self) -> usize {
        self.region.operations.len() + self.sources.len()
    }

    /// Lower to one thread per element. A single-element template may be
    /// instantiated at a different extent. Array graphs retain their shape.
    pub fn lower(&self, name: &str, shape: &[usize]) -> Result<TileIR> {
        ensure!(
            shape == self.shape() || self.shape().iter().all(|&n| n == 1),
            "pointwise shape mismatch"
        );
        let index = Expr::Mul(
            Box::new(Expr::BlockIdx(Dim::X)),
            Box::new(Expr::BlockDim(Dim::X)),
        ) + Expr::ThreadIdx(Dim::X);
        let mut builder = ScalarBuilder::default();
        builder.stmts.push(Stmt::BoundsCheck {
            extent: extent(shape)?,
        });
        let mut registers: Vec<TileVar> = Vec::with_capacity(self.operation_count());
        let mut inputs = self.region.inputs.iter().zip(&self.sources).peekable();
        let mut operations = self.operations().iter();
        for i in 0..self.operation_count() {
            let dest = if let Some((_, source)) = inputs.next_if(|(input, _)| input.value.0 == i) {
                match source {
                    Source::Slot(slot) => {
                        builder.load(ScalarMemory::Global(format!("input_{slot}")), index.clone())
                    }
                    Source::Literal(value) => builder.value(ScalarExpr::Constant(*value)),
                }
            } else {
                match operations
                    .next()
                    .context("missing pointwise operation")?
                    .kind
                {
                    RegionOpKind::Unary { op, input } => {
                        builder.value(ScalarExpr::unary(op, registers[input.0]))
                    }
                    RegionOpKind::Binary { op, lhs, rhs } => builder.value(ScalarExpr::binary(
                        ScalarBinaryOp::Arithmetic(op),
                        registers[lhs.0],
                        registers[rhs.0],
                    )),
                    RegionOpKind::Gt { lhs, rhs } => builder.gt(registers[lhs.0], registers[rhs.0]),
                    RegionOpKind::Mask { values, condition } => {
                        builder.mask(registers[values.0], registers[condition.0])
                    }
                }
            };
            registers.push(dest);
        }
        for (index_out, out) in self.region.outputs.iter().enumerate() {
            builder.store(
                ScalarMemory::Global(format!("output_{index_out}")),
                index.clone(),
                registers[out.value.0],
            );
        }
        let params = (0..self.input_count)
            .map(|i| (format!("input_{i}"), true))
            .chain((0..self.region.outputs.len()).map(|i| (format!("output_{i}"), false)))
            .map(|(name, is_input)| KernelParam {
                name,
                is_input,
                dtype: DType::F32,
            })
            .collect();
        let ir = TileIR {
            kernel_name: name.into(),
            params,
            body: Block {
                stmts: builder.stmts,
            },
            shared_mem_bytes: 0,
        };
        ir.validate_layouts()?;
        Ok(ir)
    }
}

pub(super) fn extent(shape: &[usize]) -> Result<usize> {
    ensure!(!shape.contains(&0), "pointwise extent must be positive");
    let n = shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .context("pointwise extent overflowed usize")
    })?;
    ensure!(i64::try_from(n).is_ok(), "pointwise extent exceeds i64");
    Ok(n)
}
