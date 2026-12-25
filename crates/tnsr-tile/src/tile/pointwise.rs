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
        let &first = outputs
            .first()
            .context("pointwise region requires outputs")?;
        let shape = node(first)?.shape().clone();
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
                        Source::Literal(literal(graph, n, &slots)?)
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

// Scalar constants acquire reshape and broadcast nodes when combined
// with tensors. Never look through a caller-supplied boundary to fold them.
fn literal<G>(
    graph: &TensorGraph<f32, G>,
    mut n: NodeIndex,
    slots: &HashMap<NodeIndex, usize>,
) -> Result<f32> {
    for _ in 0..graph.len() {
        match &graph[n] {
            Node::Constant { data, shape } if data.len() == 1 && shape.iter().all(|&d| d == 1) => {
                return Ok(data[0]);
            }
            Node::Reshape { .. } | Node::BroadcastAxis { .. } => {
                let [parent] = graph.inputs(n)[..] else {
                    anyhow::bail!("invalid scalar view")
                };
                ensure!(
                    !slots.contains_key(&parent),
                    "cannot inline a bound view source"
                );
                n = parent;
            }
            _ => anyhow::bail!("expected a scalar constant"),
        }
    }
    anyhow::bail!("cyclic scalar view")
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

#[cfg(test)]
impl F32Pointwise {
    // Evaluate one lane of the actual lowering, including input and output slots.
    pub(super) fn evaluate(&self, inputs: &[f32]) -> Vec<f32> {
        use crate::tensor::{BinaryOp, UnaryOp};
        let mut values = HashMap::<TileVar, f32>::new();
        let mut outputs = Vec::new();
        for stmt in self.lower("test", self.shape()).unwrap().body.stmts {
            let var = |expr: &ScalarExpr| match expr {
                ScalarExpr::Var(v) => values[v],
                _ => panic!("expected scalar SSA reference"),
            };
            let (dest, value) = match stmt {
                Stmt::BoundsCheck { .. } | Stmt::AllocTile { .. } => continue,
                Stmt::LoadScalar {
                    dest,
                    source: ScalarMemory::Global(name),
                    ..
                } => (
                    dest,
                    inputs[name["input_".len()..].parse::<usize>().unwrap()],
                ),
                Stmt::SetScalar { dest, value } => (
                    dest,
                    match value {
                        ScalarExpr::Constant(x) => x,
                        ScalarExpr::Unary { op, value } => {
                            let x = var(&value);
                            match op {
                                UnaryOp::Neg => -x,
                                UnaryOp::Exp => x.exp(),
                                UnaryOp::Log => x.ln(),
                                UnaryOp::Relu => x.max(0.0),
                            }
                        }
                        ScalarExpr::Binary {
                            op: ScalarBinaryOp::Arithmetic(op),
                            lhs,
                            rhs,
                        } => {
                            let (a, b) = (var(&lhs), var(&rhs));
                            match op {
                                BinaryOp::Add => a + b,
                                BinaryOp::Sub => a - b,
                                BinaryOp::Mul => a * b,
                                BinaryOp::Div => a / b,
                            }
                        }
                        _ => panic!("unexpected scalar instruction"),
                    },
                ),
                Stmt::Gt { dest, a, b } => (dest, if values[&a] > values[&b] { 1.0 } else { 0.0 }),
                Stmt::Mask {
                    dest,
                    values: x,
                    condition,
                } => (
                    dest,
                    if values[&condition] != 0.0 {
                        values[&x]
                    } else {
                        0.0
                    },
                ),
                Stmt::StoreScalar {
                    target: ScalarMemory::Global(name),
                    value,
                    ..
                } => {
                    assert_eq!(name, format!("output_{}", outputs.len()));
                    outputs.push(values[&value]);
                    continue;
                }
                _ => panic!("unexpected pointwise instruction"),
            };
            values.insert(dest, value);
        }
        outputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::TensorExpr;

    #[test]
    fn shared_values_constants_and_abi_order() -> Result<()> {
        let a = TensorExpr::input("a", vec![2, 3]);
        let b = TensorExpr::input("b", vec![2, 3]);
        let graph: TensorGraph<f32> = ((a - b) * -2.0).into();
        let &out = graph.toposort().last().unwrap();
        let sub = graph.inputs(out)[0];
        let [a, b] = graph.inputs(sub)[..] else {
            panic!()
        };
        let slice = F32Pointwise::extract(&graph, &[b, a], &[out, sub, a])?;
        assert_eq!(slice.used_inputs().collect::<Vec<_>>(), [a, b]);
        assert_eq!(slice.operation_count(), 5);
        assert_eq!(slice.operations().len(), 2);
        assert_eq!(slice.evaluate(&[1.0, 2.5]), [-3.0, 1.5, 2.5]);
        assert!(slice.lower("bad", &[3, 2]).is_err());
        let saved = F32Pointwise::extract(&graph, &[a, sub, b], &[out])?;
        assert_eq!(saved.used_inputs().collect::<Vec<_>>(), [sub]);
        assert_eq!(saved.lower("saved", &[2, 3])?.params.len(), 4);
        assert_eq!(saved.evaluate(&[f32::NAN, -3., f32::NAN]), [6.0]);
        Ok(())
    }

    #[test]
    fn saved_and_recomputed_gradients_use_the_same_operands() -> Result<()> {
        let pair = crate::tile::PointwiseVjp::trace(|[x, y]| {
            let product = x * y;
            product.clone() * product
        })?;
        let [x, y] = pair.inputs;
        let product = pair.graph.inputs(pair.forward)[0];
        let fwd = F32Pointwise::extract(&pair.graph, &[x, y], &[pair.forward, product])?;
        let saved = F32Pointwise::extract(
            &pair.graph,
            &[x, y, pair.incoming, product],
            &pair.gradients,
        )?;
        let replay = F32Pointwise::extract(&pair.graph, &[x, y, pair.incoming], &pair.gradients)?;
        let outputs = fwd.evaluate(&[-2., 3.]);
        assert_eq!(outputs, [36., -6.]);
        let gradients = saved.evaluate(&[-2., 3., 0.5, outputs[1]]);
        assert_eq!(gradients, [-18., 12.]);
        assert_eq!(gradients, replay.evaluate(&[-2., 3., 0.5]));
        Ok(())
    }

    #[test]
    fn rejects_unknown_boundaries_mixed_values_and_dynamic_broadcasts() {
        let a = TensorExpr::input("x", vec![3]);
        let graph: TensorGraph<f32> = (-a.clone().cast(ValueDType::BF16)).into();
        let &out = graph.toposort().last().unwrap();
        let cast = graph.inputs(out)[0];
        let x = graph.inputs(cast)[0];
        assert!(F32Pointwise::extract(&graph, &[cast], &[out]).is_err());
        assert!(F32Pointwise::extract(&graph, &[x], &[out]).is_err());
        assert!(F32Pointwise::extract(&graph, &[x, x], &[x]).is_err());
        assert!(F32Pointwise::extract(&graph, &[x], &[]).is_err());
        assert!(F32Pointwise::extract(&graph, &[], &[NodeIndex::end()]).is_err());
        let graph: TensorGraph<f32> = (a + TensorExpr::input("gain", vec![1])).into();
        let &out = graph.toposort().last().unwrap();
        assert!(F32Pointwise::extract(&graph, &[graph.inputs(out)[0]], &[out]).is_err());
    }
}
