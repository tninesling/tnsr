use crate::tensor::{BinaryOp, ReduceOp, UnaryOp};
use crate::tile::{
    Block, Dim, Expr, ScalarBinaryOp, ScalarExpr, ScalarMemory, ScalarPredicate, Stmt, TileIR,
    TileVar,
};
use std::collections::{HashMap, HashSet};
// A lockstep interpreter of the emitted IR; shared stores publish only at a
// barrier. This exercises the actual schedule without a GPU or approximate exp.
#[derive(Default)]
pub(super) struct RowMachine {
    indices: HashMap<String, usize>,
    pub targets: Vec<u32>,
    y: usize,
    row: usize,
    registers: Vec<HashMap<TileVar, f32>>,
    pub global: HashMap<String, Vec<f32>>,
    shared: HashMap<(TileVar, usize), f32>,
    pending: HashMap<(TileVar, usize), f32>,
    reads: HashSet<(TileVar, usize)>,
}
impl RowMachine {
    // Simulate one logical row and only its warp for warp-private schedules.
    pub fn new(row: usize, lanes: usize, warps: usize) -> Self {
        Self {
            row: row / warps.max(1),
            y: row % warps.max(1),
            registers: vec![HashMap::new(); if warps == 0 { lanes } else { 32 }],
            ..Self::default()
        }
    }
    pub fn run(&mut self, ir: &TileIR) {
        self.block(&ir.body, &vec![true; self.registers.len()]);
    }

    fn index(&self, e: &Expr, lane: usize) -> usize {
        match e {
            Expr::Var(v) => self.indices[v],
            Expr::Const(n) => usize::try_from(*n).unwrap(),
            Expr::ThreadIdx(Dim::X) => lane,
            Expr::BlockIdx(Dim::X) => self.row,
            Expr::ThreadIdx(Dim::Y) => self.y,
            Expr::FloorDiv(a, n) => self.index(a, lane) / n,
            Expr::Add(a, b) => self.index(a, lane) + self.index(b, lane),
            Expr::Mul(a, b) => self.index(a, lane) * self.index(b, lane),
            Expr::Mod(a, n) => self.index(a, lane) % n,
            _ => panic!("unexpected index {e:?}"),
        }
    }
    fn value(&self, e: &ScalarExpr, lane: usize) -> f32 {
        match e {
            ScalarExpr::Constant(v) => *v,
            ScalarExpr::Var(v) => self.registers[lane][v],
            ScalarExpr::Unary {
                op: UnaryOp::Exp,
                value,
            } => self.value(value, lane).exp(),
            ScalarExpr::Unary {
                op: UnaryOp::Log,
                value,
            } => self.value(value, lane).ln(),
            ScalarExpr::Select {
                condition,
                then_value,
                else_value,
            } => {
                let ScalarPredicate::IndexLt { lhs, rhs } = &**condition else {
                    panic!("expected integer comparison")
                };
                self.value(
                    if self.index(lhs, lane) < self.index(rhs, lane) {
                        then_value
                    } else {
                        else_value
                    },
                    lane,
                )
            }
            ScalarExpr::Binary { op, lhs, rhs } => {
                let (a, b) = (self.value(lhs, lane), self.value(rhs, lane));
                match op {
                    ScalarBinaryOp::Max => a.max(b),
                    ScalarBinaryOp::AddRn => a + b,
                    ScalarBinaryOp::SubRn => a - b,
                    ScalarBinaryOp::DivRn => a / b,
                    ScalarBinaryOp::MulRn => a * b,
                    ScalarBinaryOp::Arithmetic(op) => match op {
                        BinaryOp::Add => a + b,
                        BinaryOp::Sub => a - b,
                        BinaryOp::Mul => a * b,
                        BinaryOp::Div => a / b,
                    },
                }
            }
            _ => panic!("unexpected expression {e:?}"),
        }
    }
    fn block(&mut self, block: &Block, active: &[bool]) {
        for stmt in &block.stmts {
            if matches!(stmt, Stmt::AllocTile { .. }) {
                continue;
            }
            if matches!(stmt, Stmt::Barrier) {
                assert!(active.iter().all(|x| *x));
                self.shared.extend(self.pending.drain());
                self.reads.clear();
                continue;
            }
            if let Stmt::LoadIndex {
                name,
                source,
                index,
            } = stmt
            {
                assert_eq!(source, "targets");
                assert!(active.iter().all(|a| *a));
                let i = self.index(index, 0);
                assert!((1..active.len()).all(|l| self.index(index, l) == i));
                self.indices.insert(name.clone(), self.targets[i] as usize);
                continue;
            }
            if let Stmt::ForLoop {
                loop_var,
                start,
                end,
                carries,
                body,
            } = stmt
            {
                // Only uniform loop bounds occur in counted row folds.
                let range = self.index(start, 0)..self.index(end, 0);
                for (lane, &enabled) in active.iter().enumerate() {
                    if enabled {
                        for c in carries {
                            let v = self.value(&c.initial, lane);
                            self.registers[lane].insert(c.var, v);
                        }
                    }
                }
                for i in range {
                    self.indices.insert(loop_var.clone(), i);
                    self.block(body, active);
                }
                self.indices.remove(loop_var);
                continue;
            }
            if let Stmt::WarpReduce {
                dest,
                src,
                op,
                broadcast: false,
            } = stmt
            {
                assert_eq!(active, &[true; 32]);
                let mut v: Vec<_> = self.registers.iter().map(|r| r[src]).collect();
                for stride in [16, 8, 4, 2, 1] {
                    for i in 0..stride {
                        v[i] = match op {
                            ReduceOp::Sum => v[i] + v[i + stride],
                            ReduceOp::Max => v[i].max(v[i + stride]),
                            _ => panic!("unexpected mean"),
                        };
                    }
                }
                self.registers[0].insert(*dest, v[0]);
                continue;
            }
            if let Stmt::WarpBroadcastLeader { dest, src } = stmt {
                assert_eq!(active, &[true; 32]);
                let v = self.registers[0][src];
                for r in &mut self.registers {
                    r.insert(*dest, v);
                }
                continue;
            }
            if let Stmt::If {
                condition: ScalarPredicate::IndexLt { lhs, rhs },
                body,
            } = stmt
            {
                let enabled: Vec<_> = (0..active.len())
                    .map(|l| active[l] && self.index(lhs, l) < self.index(rhs, l))
                    .collect();
                self.block(body, &enabled);
                continue;
            }
            for (lane, &enabled) in active.iter().enumerate() {
                if !enabled {
                    continue;
                }
                match stmt {
                    Stmt::LoadGlobalF32x4 {
                        dests,
                        param,
                        group_index,
                        extent,
                    } => {
                        let i = self.index(group_index, lane) * 4;
                        assert!(i + 4 <= *extent);
                        for (offset, &dest) in dests.iter().enumerate() {
                            self.registers[lane].insert(dest, self.global[param][i + offset]);
                        }
                    }
                    Stmt::SetScalar { dest, value } => {
                        let v = self.value(value, lane);
                        self.registers[lane].insert(*dest, v);
                    }
                    Stmt::LoadScalar {
                        dest,
                        source,
                        index,
                    } => {
                        let i = self.index(index, lane);
                        let v = match source {
                            ScalarMemory::Global(name) => self.global[name][i],
                            ScalarMemory::Shared(tile) => {
                                let key = (*tile, i);
                                assert!(
                                    !self.pending.contains_key(&key),
                                    "unpublished shared read"
                                );
                                self.reads.insert(key);
                                self.shared[&key]
                            }
                        };
                        self.registers[lane].insert(*dest, v);
                    }
                    Stmt::StoreScalar {
                        target,
                        index,
                        value,
                    } => {
                        let i = self.index(index, lane);
                        let mut v = self.registers[lane][value];
                        match target {
                            ScalarMemory::Shared(tile) => {
                                let key = (*tile, i);
                                assert!(i < active.len());
                                assert!(
                                    !self.reads.contains(&key),
                                    "overwrite before all lanes retire"
                                );
                                assert!(self.pending.insert(key, v).is_none());
                            }
                            ScalarMemory::Global(name) => {
                                if name == "narrowed" {
                                    v = half::bf16::from_f32(v).to_f32();
                                }
                                self.global.get_mut(name).unwrap()[i] = v;
                            }
                        }
                    }
                    _ => panic!("unexpected statement {:?}", std::mem::discriminant(stmt)),
                }
            }
        }
    }
}

#[test]
fn row_discovery_tail_vector_and_order_guards() {
    use crate::ptx::PtxGraph;
    use crate::tile::{DType, TileGraph};
    use tnsr_compiler::row::{
        Precision, RowKernel, RowLayout, RowMode, RowOp, RowSearch, WarpLoads,
    };
    let ops = [
        RowOp::Input {
            slot: 0,
            layout: RowLayout::Matrix,
        },
        RowOp::Reduce(ReduceOp::Max, 0),
        RowOp::Binary(BinaryOp::Sub, 0, 1),
        RowOp::Reduce(ReduceOp::Sum, 2),
    ];
    for width in [1, 31, 33, 127, 128, 257, 512] {
        let kernel = RowKernel {
            name: "warp_tail",
            width,
            lanes: 128,
            ops: &ops,
            precision: &[Precision::Ordinary; 4],
            inputs: &[("x", DType::F32)],
            outputs: &[("y", 2, RowLayout::Matrix), ("z", 3, RowLayout::Row)],
        };
        let search = |allow_tree_change, loads| {
            kernel.discover_warps(
                6,
                RowMode::Ordered,
                RowSearch {
                    allow_tree_change,
                    ..RowSearch::default()
                },
                loads,
                |f| std::cmp::Reverse(f.vector_width),
            )
        };
        let strict = search(false, WarpLoads::Aligned16).unwrap();
        assert_eq!(strict.len(), 2);
        assert!(
            strict
                .iter()
                .all(|c| c.features.vector_width == 1 && c.features.logical_lanes == 128)
        );
        assert!(
            search(true, WarpLoads::Scalar)
                .unwrap()
                .iter()
                .all(|c| c.features.vector_width == 1)
        );
        let all = search(true, WarpLoads::Aligned16).unwrap();
        assert_eq!(all[0].features.vector_width == 4, width % 128 == 0);
        for c in all {
            let mut machine =
                RowMachine::new(5, c.features.logical_lanes, c.features.rows_per_block);
            let x: Vec<_> = (0..6 * width).map(|i| -((i % 37 + 1) as f32)).collect();
            let row = &x[5 * width..];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let expected: Vec<_> = row.iter().map(|x| x - max).collect();
            machine.global = HashMap::from([
                ("x".into(), x),
                ("y".into(), vec![1.; width * 6]),
                ("z".into(), vec![1.; 6]),
            ]);
            machine.run(&c.ir);
            assert_eq!(&machine.global["y"][5 * width..], expected);
            assert!(machine.global["y"][..5 * width].iter().all(|&v| v == 1.));
            assert_eq!(machine.global["z"][5], expected.iter().sum::<f32>());
            let mut tiles = TileGraph::from_kernels([c.ir]).unwrap();
            tiles.optimize_indices().unwrap();
            let source = PtxGraph::from(tiles).to_ptx();
            assert_eq!(
                source.contains("ld.global.v4.f32"),
                c.features.vector_width == 4
            );
        }
    }
}
