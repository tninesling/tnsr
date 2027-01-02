//! General scalar expressions and explicit loop-carried state for scheduled kernels.
//! These constructs describe execution, not new tensor operations.
use super::{Block, DType, Dim, Expr, MemorySpace, SharedLayout, Stmt, TileLayout, TileVar};
use crate::tensor::{BinaryOp, ReduceOp, UnaryOp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarBinaryOp {
    Arithmetic(BinaryOp),
    Max,
    /// Explicit round-to-nearest operations prohibit cross-edge contraction.
    AddRn,
    SubRn,
    MulRn,
    DivRn,
}

/// Round an FP32 scalar, retaining FP32 storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarRounding {
    /// Round through a finite-saturating FP8 byte with ties to even.
    Fp8(tnsr_core::fp8::Fp8Format),
    /// Round through IEEE binary16 with ties to even.
    F16,
    /// Round toward zero to an integral value.
    Trunc,
    /// Round to the nearest integral value, breaking ties away from zero.
    NearestAway,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScalarExpr {
    Constant(f32),
    Var(TileVar),
    Unary {
        op: UnaryOp,
        value: Box<Self>,
    },
    Binary {
        op: ScalarBinaryOp,
        lhs: Box<Self>,
        rhs: Box<Self>,
    },
    Select {
        condition: Box<ScalarPredicate>,
        then_value: Box<Self>,
        else_value: Box<Self>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScalarPredicate {
    IndexLt { lhs: Expr, rhs: Expr },
    Equal { lhs: ScalarExpr, rhs: ScalarExpr },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarMemory {
    Global(String),
    /// Physical element offsets in a shared allocation.
    Shared(TileVar),
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoopCarry {
    pub var: TileVar,
    pub initial: ScalarExpr,
}

impl From<TileVar> for ScalarExpr {
    fn from(var: TileVar) -> Self {
        Self::Var(var)
    }
}
impl ScalarExpr {
    pub fn unary(op: UnaryOp, value: impl Into<Self>) -> Self {
        Self::Unary {
            op,
            value: Box::new(value.into()),
        }
    }
    pub fn binary(op: ScalarBinaryOp, lhs: impl Into<Self>, rhs: impl Into<Self>) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(lhs.into()),
            rhs: Box::new(rhs.into()),
        }
    }
    pub fn select(
        condition: ScalarPredicate,
        then_value: impl Into<Self>,
        else_value: impl Into<Self>,
    ) -> Self {
        Self::Select {
            condition: Box::new(condition),
            then_value: Box::new(then_value.into()),
            else_value: Box::new(else_value.into()),
        }
    }
    pub(crate) fn index_roots(&mut self) -> Vec<&mut Expr> {
        match self {
            Self::Constant(_) | Self::Var(_) => Vec::new(),
            Self::Unary { value, .. } => value.index_roots(),
            Self::Binary { lhs, rhs, .. } => {
                let mut roots = lhs.index_roots();
                roots.extend(rhs.index_roots());
                roots
            }
            Self::Select {
                condition,
                then_value,
                else_value,
            } => {
                let mut roots = condition.index_roots();
                roots.extend(then_value.index_roots());
                roots.extend(else_value.index_roots());
                roots
            }
        }
    }
}
impl ScalarPredicate {
    pub(crate) fn index_roots(&mut self) -> Vec<&mut Expr> {
        match self {
            Self::IndexLt { lhs, rhs } => vec![lhs, rhs],
            Self::Equal { lhs, rhs } => {
                let mut roots = lhs.index_roots();
                roots.extend(rhs.index_roots());
                roots
            }
        }
    }
}

/// A builder for ordinary scalar statements. Variable IDs remain unique across
/// nested blocks; a block only changes insertion scope, never variable identity.
#[derive(Default)]
pub struct ScalarBuilder {
    next_var: usize,
    next_loop: usize,
    pub stmts: Vec<super::Stmt>,
}
impl ScalarBuilder {
    /// Reserve IDs owned by allocations already present in a scheduled kernel.
    pub(super) fn starting_at(next_var: usize) -> Self {
        Self {
            next_var,
            ..Self::default()
        }
    }
    pub fn var(&mut self) -> TileVar {
        let var = TileVar(self.next_var);
        self.next_var += 1;
        var
    }
    pub fn set(&mut self, var: TileVar, value: impl Into<ScalarExpr>) {
        self.stmts.push(super::Stmt::SetScalar {
            dest: var,
            value: value.into(),
        });
    }
    pub fn value(&mut self, value: ScalarExpr) -> TileVar {
        let var = self.var();
        self.set(var, value);
        var
    }
    pub fn round(&mut self, src: TileVar, mode: ScalarRounding) -> TileVar {
        let dest = self.var();
        self.stmts
            .push(super::Stmt::RoundScalar { dest, src, mode });
        dest
    }
    // These operations share Tile statements with the register builder
    // and require a declared destination, unlike SetScalar.
    fn register(&mut self) -> TileVar {
        let var = self.var();
        self.stmts.push(super::Stmt::AllocTile {
            var,
            space: super::MemorySpace::Register,
            layout: super::TileLayout::ThreadScalar,
            dtype: super::DType::F32,
            rows: 1,
            cols: 1,
        });
        var
    }

    pub fn sqrt(&mut self, src: TileVar) -> TileVar {
        let dest = self.register();
        self.stmts.push(super::Stmt::Sqrt { dest, src });
        dest
    }

    /// Caller proves 16-byte base alignment and a complete F32 group.
    pub fn load_f32x4(&mut self, param: &str, group_index: Expr, extent: usize) -> [TileVar; 4] {
        let dests = std::array::from_fn(|_| self.register());
        self.stmts.push(Stmt::LoadGlobalF32x4 {
            dests,
            param: param.into(),
            group_index,
            extent,
        });
        dests
    }

    pub fn gt(&mut self, a: TileVar, b: TileVar) -> TileVar {
        let dest = self.register();
        self.stmts.push(super::Stmt::Gt { dest, a, b });
        dest
    }

    pub fn mask(&mut self, values: TileVar, condition: TileVar) -> TileVar {
        let dest = self.register();
        self.stmts.push(super::Stmt::Mask {
            dest,
            values,
            condition,
        });
        dest
    }

    /// Allocate a dense row-major shared tile. The kernel owns byte accounting.
    pub fn shared(&mut self, rows: usize, cols: usize, dtype: DType) -> TileVar {
        self.shared_layout(rows, cols, dtype, SharedLayout::row_major(cols))
    }
    pub fn shared_layout(
        &mut self,
        rows: usize,
        cols: usize,
        dtype: DType,
        physical: SharedLayout,
    ) -> TileVar {
        let var = self.var();
        self.stmts.push(Stmt::AllocTile {
            var,
            space: MemorySpace::Shared,
            layout: TileLayout::Shared(physical),
            dtype,
            rows,
            cols,
        });
        var
    }

    /// Private round-trip through a shared slot in a one-dimensional block.
    /// A lane must own the same slot for both accesses.
    pub fn lane_checkpoint(&mut self, slot: TileVar, value: TileVar) -> TileVar {
        let lane = Expr::ThreadIdx(Dim::X);
        self.store(ScalarMemory::Shared(slot), lane.clone(), value);
        self.load(ScalarMemory::Shared(slot), lane)
    }

    /// Bind a U32 index in this scope. Dependent reads must remain after the load.
    pub fn load_index(&mut self, name: &str, source: &str, index: Expr) -> Expr {
        self.stmts.push(super::Stmt::LoadIndex {
            name: name.into(),
            source: source.into(),
            index,
        });
        Expr::Var(name.into())
    }

    /// Read one column of an indirectly addressed dense row. The caller
    /// checks the row range and predicates any incomplete final columns.
    pub fn gather(
        &mut self,
        source: ScalarMemory,
        row: Expr,
        width: usize,
        column: Expr,
    ) -> TileVar {
        self.load(source, row * width + column)
    }

    pub fn load(&mut self, source: ScalarMemory, index: Expr) -> TileVar {
        let dest = self.var();
        self.stmts.push(super::Stmt::LoadScalar {
            dest,
            source,
            index,
        });
        dest
    }
    pub fn store(&mut self, target: ScalarMemory, index: Expr, value: TileVar) {
        self.stmts.push(super::Stmt::StoreScalar {
            target,
            index,
            value,
        });
    }
    pub fn block(
        &mut self,
        build: impl FnOnce(&mut Self) -> anyhow::Result<()>,
    ) -> anyhow::Result<Block> {
        let outer = std::mem::take(&mut self.stmts);
        let result = build(self);
        let body = Block {
            stmts: std::mem::replace(&mut self.stmts, outer),
        };
        result?;
        Ok(body)
    }
    pub fn when(
        &mut self,
        condition: ScalarPredicate,
        build: impl FnOnce(&mut Self) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let body = self.block(build)?;
        self.stmts.push(super::Stmt::If { condition, body });
        Ok(())
    }
    pub fn loop_name(&mut self, prefix: &str) -> String {
        let id = self.next_loop;
        self.next_loop += 1;
        format!("{prefix}_{id}")
    }
    pub fn fold(
        &mut self,
        loop_var: String,
        extent: Expr,
        carries: Vec<LoopCarry>,
        build: impl FnOnce(&mut Self, Expr) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let body = self.block(|builder| build(builder, Expr::Var(loop_var.clone())))?;
        self.stmts.push(super::Stmt::ForLoop {
            loop_var,
            start: Expr::Const(0),
            end: extent,
            carries,
            body,
        });
        Ok(())
    }
    /// Broadcast lane zero's raw F32 bits over a full active warp. All 32 lanes
    /// must participate under identical control; this is not an all-reduction.
    pub fn warp_broadcast_leader(&mut self, src: TileVar) -> TileVar {
        let dest = self.var();
        self.stmts
            .push(super::Stmt::WarpBroadcastLeader { dest, src });
        dest
    }
    /// Fold a power of two logical groups onto one full physical warp.
    /// Each lane owns partials for logical lanes x + 32*g in group order.
    /// Preserve the descending tree and broadcast only the leader's bits.
    pub fn warp_merge(&mut self, groups: &mut [TileVar], op: ReduceOp) -> anyhow::Result<TileVar> {
        anyhow::ensure!(groups.len().is_power_of_two(), "invalid warp group count");
        let combine = match op {
            ReduceOp::Sum => ScalarBinaryOp::Arithmetic(BinaryOp::Add),
            ReduceOp::Max => ScalarBinaryOp::Max,
            ReduceOp::Mean => anyhow::bail!("divide after merging warp sums"),
        };
        let mut active = groups.len();
        while active > 1 {
            active /= 2;
            for i in 0..active {
                groups[i] = self.value(ScalarExpr::binary(combine, groups[i], groups[i + active]));
            }
        }
        let leader = self.warp_reduce(groups[0], op);
        Ok(self.warp_broadcast_leader(leader))
    }

    pub fn warp_reduce(&mut self, src: TileVar, op: ReduceOp) -> TileVar {
        let dest = self.var();
        self.stmts.push(super::Stmt::WarpReduce {
            dest,
            src,
            op,
            broadcast: false,
        });
        dest
    }
    /// All 32 lanes must participate; the result is available in every lane.
    pub fn warp_all_reduce(&mut self, src: TileVar, op: ReduceOp) -> TileVar {
        let dest = self.var();
        self.stmts.push(super::Stmt::WarpReduce {
            dest,
            src,
            op,
            broadcast: true,
        });
        dest
    }
    pub fn barrier(&mut self) {
        self.stmts.push(super::Stmt::Barrier);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::{DType, KernelParam, TileIR};

    fn ir(builder: ScalarBuilder) -> TileIR {
        TileIR {
            kernel_name: "scalar_scope".into(),
            params: vec![KernelParam {
                name: "output".into(),
                dtype: DType::F32,
                is_input: false,
            }],
            body: Block {
                stmts: builder.stmts,
            },
            shared_mem_bytes: 0,
        }
    }
    #[test]
    fn scalar_rounding_requires_defined_f32_and_produces_f32() {
        for mode in [
            ScalarRounding::F16,
            ScalarRounding::Trunc,
            ScalarRounding::NearestAway,
        ] {
            let mut b = ScalarBuilder::default();
            let undefined = b.var();
            b.round(undefined, mode);
            assert!(ir(b).validate_layouts().is_err());

            let mut b = ScalarBuilder::default();
            let x = b.value(ScalarExpr::Constant(-1.5));
            let rounded = b.round(x, mode);
            assert_ne!(x, rounded);
            b.store(
                ScalarMemory::Global("output".into()),
                Expr::Const(0),
                rounded,
            );
            ir(b).validate_layouts().unwrap();
        }
    }

    #[test]
    fn carries_escape_empty_loops_but_body_definitions_do_not() {
        let mut builder = ScalarBuilder::default();
        let carry = builder.var();
        let local = builder.var();
        builder
            .fold(
                "empty".into(),
                Expr::Const(0),
                vec![LoopCarry {
                    var: carry,
                    initial: ScalarExpr::Constant(7.0),
                }],
                |builder, _| {
                    builder.set(local, ScalarExpr::Constant(9.0));
                    Ok(())
                },
            )
            .unwrap();
        builder.store(ScalarMemory::Global("output".into()), Expr::Const(0), carry);
        let mut ir = ir(builder);
        ir.validate_layouts().unwrap();
        ir.body.stmts.push(crate::tile::Stmt::StoreScalar {
            target: ScalarMemory::Global("output".into()),
            index: Expr::Const(0),
            value: local,
        });
        assert!(
            ir.validate_layouts()
                .unwrap_err()
                .to_string()
                .contains("invalid layouts")
        );
    }
    #[test]
    fn rejects_use_before_definition_and_duplicate_carries() {
        let mut builder = ScalarBuilder::default();
        let missing = builder.var();
        let dest = builder.var();
        builder.set(dest, missing);
        assert!(ir(builder).validate_layouts().is_err());
        let mut builder = ScalarBuilder::default();
        let carry = builder.var();
        builder
            .fold(
                "loop".into(),
                Expr::Const(1),
                vec![
                    LoopCarry {
                        var: carry,
                        initial: ScalarExpr::Constant(0.0),
                    },
                    LoopCarry {
                        var: carry,
                        initial: ScalarExpr::Constant(1.0),
                    },
                ],
                |_, _| Ok(()),
            )
            .unwrap();
        assert!(ir(builder).validate_layouts().is_err());
    }
}

#[cfg(test)]
mod warp_broadcast_leader_tests;
