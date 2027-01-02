use super::*;
use crate::{
    graph::NodeIndex,
    tile::{RegionValue, VirtualTensor},
};

fn input(slot: usize, shape: &[usize]) -> Op {
    let node = NodeIndex::new(slot);
    Op::Input(RegionInput {
        node,
        value: RegionValue(slot),
        tensor: VirtualTensor::identity(node, shape.to_vec(), DType::F32),
        source_shape: shape.to_vec(),
    })
}

fn program(ops: Vec<Op>) -> Program {
    Program {
        output: ops.len() - 1,
        ops,
    }
}

// Inspect the actual address sequence and branch scopes on the host.
#[derive(Default)]
struct Lane {
    id: usize,
    bindings: HashMap<String, usize>,
    loads: Vec<(String, usize)>,
    stores: Vec<usize>,
}
impl Lane {
    fn index(&self, x: &Expr) -> usize {
        match x {
            Expr::Var(v) => self.bindings[v],
            Expr::Const(v) => *v as usize,
            Expr::ThreadIdx(Dim::X) => self.id % THREADS,
            Expr::BlockIdx(Dim::X) => self.id / THREADS,
            Expr::Mod(a, n) => self.index(a) % n,
            Expr::FloorDiv(a, n) => self.index(a) / n,
            Expr::ShiftRight(a, n) => self.index(a) >> n,
            Expr::BitAnd(a, n) => self.index(a) & (*n as usize),
            Expr::Add(a, b) => self.index(a).wrapping_add(self.index(b)),
            Expr::Sub(a, b) => self.index(a).wrapping_sub(self.index(b)),
            Expr::Mul(a, b) => self.index(a).wrapping_mul(self.index(b)),
            _ => panic!("unexpected index {x:?}"),
        }
    }
    fn trace(&mut self, block: &Block) {
        for stmt in &block.stmts {
            match stmt {
                Stmt::BoundsCheck { extent } if self.id >= *extent => return,
                Stmt::LetIndex { name, value } => {
                    self.bindings.insert(name.clone(), self.index(value));
                }
                Stmt::LoadScalar {
                    source: ScalarMemory::Global(name),
                    index,
                    ..
                } => self.loads.push((name.clone(), self.index(index))),
                Stmt::StoreScalar {
                    target: ScalarMemory::Global(_),
                    index,
                    ..
                } => self.stores.push(self.index(index)),
                Stmt::If {
                    condition: ScalarPredicate::IndexLt { lhs, rhs },
                    body,
                } if self.index(lhs) < self.index(rhs) => self.trace(body),
                _ => {}
            }
        }
    }
    fn run(id: usize, ir: &TileIR) -> Self {
        let mut lane = Self {
            id,
            ..Default::default()
        };
        lane.trace(&ir.body);
        lane
    }
}

#[test]
fn sibling_outputs_share_loads_across_views() -> Result<()> {
    let ops = vec![
        input(0, &[7, 42, 6]),
        Op::Reshape(0, vec![7, 42, 2, 3]),
        Op::Permute(1, vec![0, 2, 1, 3]),
        Op::Narrow {
            input: 2,
            axis: 1,
            start: 0,
            len: 1,
        },
        Op::Narrow {
            input: 2,
            axis: 1,
            start: 1,
            len: 1,
        },
        Op::Binary(BinaryOp::Sub, 3, 4),
        Op::Binary(BinaryOp::Add, 3, 4),
        Op::Concat {
            inputs: vec![5, 6],
            axis: 1,
        },
        Op::Permute(7, vec![0, 2, 1, 3]),
        Op::Reshape(8, vec![7, 42 * 6]),
    ];
    let (mut ir, n) = lower(&program(ops), DType::BF16)?;
    assert_eq!(n, 7 * 42 * 3);
    ir.optimize_indices()?;
    for id in 0..n {
        let lane = Lane::run(id, &ir);
        let left = (id / 3) * 6 + id % 3;
        assert_eq!(
            lane.loads,
            [("input_0".into(), left), ("input_0".into(), left + 3)]
        );
        assert_eq!(lane.stores, [left, left + 3]);
    }
    assert!(Lane::run(n, &ir).stores.is_empty());
    Ok(())
}

#[test]
fn guarded_segments_only_read_matching_argument() -> Result<()> {
    let (mut ir, n) = lower(
        &program(vec![
            input(1, &[2, 3, 5]),
            input(0, &[2, 1, 5]),
            Op::Broadcast {
                input: 1,
                axis: 1,
                len: 4,
            },
            Op::Concat {
                inputs: vec![0, 2],
                axis: 1,
            },
        ]),
        DType::F32,
    )?;
    ir.optimize_indices()?;
    assert_eq!(n, 70);
    for id in 0..n {
        let lane = Lane::run(id, &ir);
        let offset = id % 35;
        let expected = if offset < 15 {
            ("input_1".into(), id / 35 * 15 + offset)
        } else {
            ("input_0".into(), id / 35 * 5 + id % 5)
        };
        assert_eq!(lane.loads, [expected]);
        assert_eq!(lane.stores, [id]);
    }
    Ok(())
}

#[test]
fn aligned_padding_preserves_both_rounds() -> Result<()> {
    let (ir, n) = lower(
        &program(vec![
            input(0, &[4, 3]),
            input(1, &[4, 6]),
            Op::Concat {
                inputs: vec![0, 1],
                axis: 1,
            },
            Op::Concat {
                inputs: vec![1, 0],
                axis: 1,
            },
            Op::RoundBF16(2),
            Op::RoundBF16(3),
            Op::Binary(BinaryOp::Add, 4, 5),
        ]),
        DType::BF16,
    )?;
    assert_eq!(n, 12);
    assert!(!ir.body.stmts.iter().any(|s| matches!(s, Stmt::If { .. })));
    let rounds = ir
        .body
        .stmts
        .iter()
        .filter(|s| {
            matches!(
                s,
                Stmt::StoreScalar {
                    target: ScalarMemory::Shared(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(rounds, 6);
    for i in 0..n {
        let lane = Lane::run(i, &ir);
        let left = i / 3 * 9 + i % 3;
        assert_eq!(lane.stores, [left, left + 3, left + 6]);
    }
    Ok(())
}

#[test]
fn reject_invalid_accesses() {
    for op in [
        Op::Permute(0, vec![0, 0]),
        Op::Binary(BinaryOp::Add, 0, 1),
        Op::Narrow {
            input: 0,
            axis: 1,
            start: usize::MAX,
            len: 1,
        },
        Op::Broadcast {
            input: 0,
            axis: 0,
            len: 3,
        },
        Op::Concat {
            inputs: vec![0],
            axis: 2,
        },
        Op::Reshape(0, vec![0]),
    ] {
        assert!(lower(&program(vec![input(0, &[2, 3]), op]), DType::F32).is_err());
    }
}
#[test]
fn repeated_producer_calls_share_parameters_but_have_distinct_bindings() -> Result<()> {
    let mut source = input(0, &[3, 7]);
    if let Op::Input(ref mut slot) = source {
        slot.tensor = slot.tensor.permute(&[1, 0])?;
    }
    let p = program(vec![
        source,
        Op::Narrow {
            input: 0,
            axis: 0,
            start: 1,
            len: 4,
        },
        Op::Neg(1),
    ]);
    assert_eq!(p.output_shape()?, [4, 3]);
    let mut b = ScalarBuilder::default();
    for base in [0, 6] {
        lower_element(
            &p,
            &mut b,
            Expr::ThreadIdx(Dim::X) + Expr::Const(base),
            None,
            "arg_",
        )?;
    }
    let bindings: Vec<_> = b
        .stmts
        .iter()
        .filter_map(|s| {
            if let Stmt::LetIndex { name, .. } = s {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(bindings.len(), 2);
    assert_ne!(bindings[0], bindings[1]);
    let block = Block { stmts: b.stmts };
    for id in 0..6 {
        let mut lane = Lane {
            id,
            ..Default::default()
        };
        lane.trace(&block);
        let start = id % 3 * 7 + id / 3 + 1;
        assert_eq!(
            lane.loads,
            [
                ("arg_input_0".into(), start),
                ("arg_input_0".into(), start + 2)
            ]
        );
    }
    Ok(())
}
