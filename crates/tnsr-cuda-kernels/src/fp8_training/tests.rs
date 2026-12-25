use super::*;
use crate::tile::{Dim, Expr, IndexExpr, IndexPredicate, ScalarValue, Stmt};
use crate::tile::{ScalarBinaryOp as Op, ScalarExpr as E, ScalarMemory, ScalarPredicate, TileVar};
use Fp8Format::{E4M3, E5M2};
use std::collections::HashMap;
use tnsr_core::graph::NodeIndex;

// Tile IR index arithmetic wraps unsigned operands, including negative constants.
fn index(e: &Expr, i: usize) -> usize {
    let at = |e| index(e, i);
    match e {
        Expr::Const(v) => *v as usize,
        Expr::BlockDim(Dim::X) => 256,
        Expr::BlockIdx(Dim::X) => i / 256,
        Expr::ThreadIdx(Dim::X) => i % 256,
        Expr::Add(a, b) => at(a).wrapping_add(at(b)),
        Expr::Sub(a, b) => at(a).wrapping_sub(at(b)),
        Expr::Mul(a, b) => at(a).wrapping_mul(at(b)),
        Expr::FloorDiv(a, n) => at(a) / n,
        Expr::Mod(a, n) => at(a) % n,
        Expr::ShiftRight(a, n) => at(a) >> n,
        Expr::BitAnd(a, n) => at(a) & usize::try_from(*n).unwrap(),
        _ => panic!("unexpected index {e:?}"),
    }
}

// Simulate the optimized addressing and dataflow. The input at offset j
// holds 2*(j+1), so the normalized value identifies the load uniquely and
// padding remains distinguishable from an access to the first element.
struct Lane<'a> {
    word: usize,
    regs: HashMap<TileVar, f32>,
    expected: &'a [usize],
    format: Fp8Format,
    loads: Vec<usize>,
    stores: usize,
}

impl Lane<'_> {
    fn run(&mut self, stmts: &[Stmt]) {
        let word = self.word;
        for stmt in stmts {
            match stmt {
                Stmt::BoundsCheck { extent } => {
                    assert_eq!(*extent, self.expected.len().div_ceil(4))
                }
                Stmt::LoadScalar {
                    dest,
                    source: ScalarMemory::Global(name),
                    index: i,
                } => {
                    let address = index(i, word);
                    let value = match name.as_str() {
                        "scale" => {
                            assert_eq!(address, 0);
                            2.
                        }
                        "input" => {
                            self.loads.push(address);
                            2. * (address + 1) as f32
                        }
                        _ => panic!("unknown buffer {name}"),
                    };
                    self.regs.insert(*dest, value);
                }
                Stmt::SetScalar { dest, value } => {
                    let get = |e: &E| match e {
                        E::Var(v) => self.regs[v],
                        E::Constant(c) => *c,
                        _ => panic!("unexpected operand {e:?}"),
                    };
                    let value = match value {
                        E::Binary {
                            op: Op::DivRn,
                            lhs,
                            rhs,
                        } => get(lhs) / get(rhs),
                        _ => get(value),
                    };
                    self.regs.insert(*dest, value);
                }
                Stmt::If {
                    condition: ScalarPredicate::IndexLt { lhs, rhs },
                    body,
                } => {
                    if index(lhs, word) < index(rhs, word) {
                        self.run(&body.stmts);
                    }
                }
                Stmt::StoreFp8x4 {
                    target,
                    index: i,
                    values,
                    e5m2,
                } => {
                    assert_eq!(target, "output");
                    assert_eq!(*e5m2, self.format == E5M2);
                    assert_eq!(index(i, word), word);
                    for (byte, value) in values.iter().enumerate() {
                        let expected = self.expected.get(word * 4 + byte).map_or(0, |i| i + 1);
                        assert_eq!(self.regs[value], expected as f32);
                    }
                    self.stores += 1;
                }
                _ => panic!("unexpected packing operation {stmt:?}"),
            }
        }
    }
}

fn check(mut ir: TileIR, dtype: DType, format: Fp8Format, expected: &[usize]) -> Result<()> {
    ir.validate_layouts()?;
    ir.optimize_indices_with_sharing(false)?;
    assert_eq!(
        ir.params
            .iter()
            .map(|p| (p.dtype, p.is_input))
            .collect::<Vec<_>>(),
        [(dtype, true), (DType::F32, true), (DType::U32, false)]
    );
    assert!(matches!(
        ir.body.stmts.first(),
        Some(Stmt::BoundsCheck { .. })
    ));
    for (word, chunk) in expected.chunks(4).enumerate() {
        let mut lane = Lane {
            word,
            regs: HashMap::new(),
            expected,
            format,
            loads: Vec::new(),
            stores: 0,
        };
        lane.run(&ir.body.stmts);
        assert_eq!(lane.loads, chunk);
        assert_eq!(lane.stores, 1);
    }
    Ok(())
}

#[test]
fn forward_dx_dw_pack_orientation() -> Result<()> {
    for dtype in [DType::F32, DType::BF16] {
        // Forward X @ Wᵀ packs X,W. dX = dY @ W packs dY,Wᵀ.
        // d(Wᵀ) = Xᵀ @ dY packs Xᵀ,dYᵀ.
        let (m, n, k) = (32, 64, 96);
        for (rows, cols) in [(m, k), (n, k), (m, n)] {
            let view = VirtualTensor::identity(NodeIndex::new(7), vec![rows, cols], dtype);
            let identity: Vec<_> = (0..rows * cols).collect();
            let transposed: Vec<_> = identity
                .iter()
                .map(|i| (i % rows) * cols + i / rows)
                .collect();
            for logical_t in [false, true] {
                let logical = if logical_t {
                    view.permute(&[1, 0])?
                } else {
                    view.clone()
                };
                for rhs in [false, true] {
                    let expected = if logical_t ^ rhs {
                        &transposed
                    } else {
                        &identity
                    };
                    check(
                        pack_chain(&logical, &view.shape, &[], rhs, E4M3)?,
                        dtype,
                        E4M3,
                        expected,
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn composed_permutation_reshape_and_last_axes_swap_preserve_full_map() -> Result<()> {
    let dtype = DType::BF16;
    let base = VirtualTensor::identity(NodeIndex::new(1), vec![2, 3, 5], dtype);
    let matrix = base
        .permute(&[1, 0, 2])?
        .reshape(vec![6, 5])?
        .permute(&[1, 0])?;
    let chain = [
        TensorGraphNode::Permute {
            axes: vec![1, 0, 2],
            shape: vec![3, 2, 5],
        },
        TensorGraphNode::Reshape { shape: vec![6, 5] },
        TensorGraphNode::Transpose { shape: vec![5, 6] },
    ];
    for rhs in [false, true] {
        let expected: Vec<_> = (0..30)
            .map(|i| {
                let (row, col) = if rhs { (i / 5, i % 5) } else { (i % 6, i / 6) };
                ((row % 2) * 3 + row / 2) * 5 + col
            })
            .collect();
        check(
            pack_chain(&matrix, &base.shape, &chain, rhs, E4M3)?,
            dtype,
            E4M3,
            &expected,
        )?;
    }
    assert!(pack_chain(&matrix, &base.shape, &[], false, E4M3).is_err());
    let simple = base.reshape(vec![6, 5])?;
    check(
        pack_chain(&simple, &base.shape, &[], false, E4M3)?,
        dtype,
        E4M3,
        &(0..30).collect::<Vec<_>>(),
    )?;
    Ok(())
}

#[test]
fn rejects_incomplete_views_unsupported_types_and_offset_forgeries() -> Result<()> {
    let dtype = DType::F32;
    let view = VirtualTensor::identity(NodeIndex::new(3), vec![5, 7], dtype);
    let reject = |v: &VirtualTensor| assert!(pack_chain(v, &view.shape, &[], true, E4M3).is_err());
    let mut bad = view.clone();
    bad.access.results[0] = IndexExpr::Const(0);
    reject(&bad);
    bad.access.results[0] = IndexExpr::Const(5);
    reject(&bad);
    bad = view.clone();
    bad.predicate = Some(IndexPredicate::And(vec![]));
    reject(&bad);
    bad = view.clone();
    bad.out_of_bounds = Some(ScalarValue::F32(0));
    reject(&bad);
    reject(&view.reshape(vec![35])?);
    assert!(pack_chain(&view, &[1, 7], &[], false, E4M3).is_err());
    let broadcast = TensorGraphNode::BroadcastAxis {
        axis: 0,
        shape: view.shape.clone(),
    };
    assert!(pack_chain(&view, &view.shape, &[broadcast], false, E4M3).is_err());

    for unsupported in [DType::U32, DType::F16] {
        let bad = VirtualTensor::identity(view.source, view.shape.clone(), unsupported);
        assert!(pack_chain(&bad, &bad.shape, &[], true, E4M3).is_err());
    }
    for len in [0, usize::MAX] {
        let bad = VirtualTensor::identity(view.source, vec![2, len], dtype);
        assert!(pack_chain(&bad, &bad.shape, &[], true, E4M3).is_err());
    }
    Ok(())
}

#[test]
fn broadcast_gradients_guard_the_shorter_physical_input() -> Result<()> {
    for dtype in [DType::F32, DType::BF16] {
        let base = VirtualTensor::identity(NodeIndex::new(1), vec![1, 13], dtype);
        let matrix = base.broadcast_axis(0, 29)?;
        let chain = [TensorGraphNode::BroadcastAxis {
            axis: 0,
            shape: matrix.shape.clone(),
        }];
        for rhs in [false, true] {
            let expected: Vec<_> = (0..29 * 13)
                .map(|i| if rhs { i / 29 } else { i % 13 })
                .collect();
            let ir = pack_chain(&matrix, &base.shape, &chain, rhs, E5M2)?;

            check(ir, dtype, E5M2, &expected)?;
        }
        assert!(pack_chain(&matrix, &base.shape, &[], true, E4M3).is_err());
        let bad = TensorGraphNode::BroadcastAxis {
            axis: 3,
            shape: matrix.shape.clone(),
        };
        assert!(pack_chain(&matrix, &base.shape, &[bad], true, E4M3).is_err());
        let scalar = VirtualTensor::identity(NodeIndex::new(1), vec![1], dtype);
        let expanded = scalar.broadcast_axis(0, 256)?.reshape(vec![16, 16])?;
        let chain = [
            TensorGraphNode::BroadcastAxis {
                axis: 0,
                shape: vec![256],
            },
            TensorGraphNode::Reshape {
                shape: expanded.shape.clone(),
            },
        ];
        check(
            pack_chain(&expanded, &scalar.shape, &chain, true, E4M3)?,
            dtype,
            E4M3,
            &[0; 256],
        )?;
    }
    Ok(())
}
