//! Ordered FP32 reductions for fused row programs.

use super::{
    DType, Dim, Expr, MemorySpace, ScalarBinaryOp, ScalarBuilder, ScalarExpr, ScalarMemory,
    ScalarPredicate, SharedLayout, Stmt, TileLayout, TileVar,
};
use crate::tensor::{BinaryOp, ReduceOp};
use anyhow::{Result, ensure};

/// One block per row, with exactly `lanes` threads in X and no other thread
/// dimensions. Every lane must reach every reduction, including all its barriers.
#[derive(Debug, Clone, Copy)]
pub struct RowTree {
    lanes: usize,
}

impl RowTree {
    pub fn new(lanes: usize) -> Result<Self> {
        ensure!(
            lanes.is_power_of_two() && lanes <= 1024,
            "row tree requires a power of two from 1 to 1024 lanes"
        );
        Ok(Self { lanes })
    }

    /// Shared bytes required for each call to [Self::scratch].
    pub fn scratch_bytes(&self) -> usize {
        self.lanes * size_of::<f32>()
    }

    pub fn scratch(&self, b: &mut ScalarBuilder) -> TileVar {
        let var = b.var();
        b.stmts.push(Stmt::AllocTile {
            var,
            space: MemorySpace::Shared,
            layout: TileLayout::Shared(SharedLayout::row_major(self.lanes)),
            dtype: DType::F32,
            rows: 1,
            cols: self.lanes,
        });
        var
    }

    /// Materialize an FP32 rounding boundary. Use a separate allocation for
    /// checkpoints. Each lane reads only its own slot, so it can reuse that
    /// slot across checkpoints without a barrier.
    pub fn checkpoint(&self, b: &mut ScalarBuilder, scratch: TileVar, value: TileVar) -> TileVar {
        let lane = Expr::ThreadIdx(Dim::X);
        b.store(ScalarMemory::Shared(scratch), lane.clone(), value);
        b.load(ScalarMemory::Shared(scratch), lane)
    }

    /// Add each lane's inputs in order, then halve the active lanes at each
    /// level. Supply a fresh [Self::scratch] for each sum. The final broadcast
    /// has no trailing barrier to protect readers against a subsequent write.
    pub fn sum(
        &self,
        b: &mut ScalarBuilder,
        scratch: TileVar,
        values: &[TileVar],
    ) -> Result<TileVar> {
        ensure!(
            !values.is_empty(),
            "row sum needs at least one value per lane"
        );
        let mut partial = b.value(ScalarExpr::Constant(0.0));
        for &value in values {
            partial = b.value(ScalarExpr::binary(ScalarBinaryOp::AddRn, partial, value));
        }
        self.tree(b, scratch, partial, |b, peer| {
            let sum = b.value(ScalarExpr::binary(
                ScalarBinaryOp::Arithmetic(BinaryOp::Add),
                partial,
                peer,
            ));
            b.set(partial, sum);
        })?;
        Ok(b.load(ScalarMemory::Shared(scratch), Expr::Const(0)))
    }

    /// Reduce one caller-initialized partial per lane, updating its register
    /// in place. A final barrier protects the broadcast before scratch reuse.
    pub fn reduce_partial(
        &self,
        b: &mut ScalarBuilder,
        scratch: TileVar,
        partial: TileVar,
        op: ReduceOp,
    ) -> Result<TileVar> {
        self.reduce_to_shared(b, scratch, partial, op)?;
        let result = b.load(ScalarMemory::Shared(scratch), Expr::Const(0));
        b.barrier();
        Ok(result)
    }

    /// Leave the reduced value in shared slot zero after the final barrier.
    /// Callers can restrict the final load to the leader. All readers must
    /// finish before any lane reuses the scratch space.
    pub fn reduce_to_shared(
        &self,
        b: &mut ScalarBuilder,
        scratch: TileVar,
        partial: TileVar,
        op: ReduceOp,
    ) -> Result<()> {
        let combine = match op {
            ReduceOp::Sum => ScalarBinaryOp::Arithmetic(BinaryOp::Add),
            ReduceOp::Max => ScalarBinaryOp::Max,
            ReduceOp::Mean => anyhow::bail!("row partials require sum or max"),
        };
        self.tree(b, scratch, partial, |b, peer| {
            b.set(partial, ScalarExpr::binary(combine, partial, peer));
        })
    }

    fn tree(
        &self,
        b: &mut ScalarBuilder,
        scratch: TileVar,
        partial: TileVar,
        update: impl Fn(&mut ScalarBuilder, TileVar),
    ) -> Result<()> {
        let lane = Expr::ThreadIdx(Dim::X);
        let memory = ScalarMemory::Shared(scratch);
        b.store(memory.clone(), lane.clone(), partial);
        b.barrier();
        let mut stride = i64::try_from(self.lanes / 2)?;
        while stride > 0 {
            let active = ScalarPredicate::IndexLt {
                lhs: lane.clone(),
                rhs: Expr::Const(stride),
            };
            b.when(active, |b| {
                let peer = b.load(memory.clone(), lane.clone() + Expr::Const(stride));
                update(b, peer);
                b.store(memory.clone(), lane.clone(), partial);
                Ok(())
            })?;
            b.barrier();
            stride /= 2;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_invalid_trees_and_empty_input() -> Result<()> {
        for lanes in [0, 3, 2048] {
            assert!(RowTree::new(lanes).is_err());
        }
        let tree = RowTree::new(1)?;
        let mut b = ScalarBuilder::default();
        let scratch = tree.scratch(&mut b);
        assert!(tree.sum(&mut b, scratch, &[]).is_err());
        let partial = b.var();
        assert!(
            tree.reduce_partial(&mut b, scratch, partial, ReduceOp::Mean)
                .is_err()
        );
        assert_eq!(b.stmts.len(), 1);
        Ok(())
    }

    #[test]
    fn in_place_partials_fence_each_broadcast_before_scratch_reuse() -> Result<()> {
        let tree = RowTree::new(128)?;
        let mut b = ScalarBuilder::default();
        let scratch = tree.scratch(&mut b);
        let memory = ScalarMemory::Shared(scratch);
        for (op, combine) in [
            (ReduceOp::Max, ScalarBinaryOp::Max),
            (ReduceOp::Sum, ScalarBinaryOp::Arithmetic(BinaryOp::Add)),
        ] {
            let start = b.stmts.len();
            let partial = b.var();
            let out = tree.reduce_partial(&mut b, scratch, partial, op)?;
            let [
                Stmt::StoreScalar { target, value, .. },
                Stmt::Barrier,
                levels @ ..,
                Stmt::LoadScalar {
                    dest,
                    source,
                    index: Expr::Const(0),
                },
                Stmt::Barrier,
            ] = &b.stmts[start..]
            else {
                panic!("incomplete partial reduction")
            };
            assert_eq!((*value, *dest), (partial, out));
            assert_eq!((target, source), (&memory, &memory));
            assert_eq!(levels.len(), 14);
            for level in levels.chunks_exact(2) {
                let [Stmt::If { body, .. }, Stmt::Barrier] = level else {
                    panic!("missing uniform reduction barrier")
                };
                assert!(matches!(&body.stmts[..], [
                    Stmt::LoadScalar { dest: peer, .. },
                    Stmt::SetScalar { dest, value },
                    Stmt::StoreScalar { value: stored, .. }
                ] if *dest == partial && *stored == partial
                    && *value == ScalarExpr::binary(combine, partial, *peer)));
            }
        }
        Ok(())
    }

    #[test]
    fn ordered_lane_sums_and_uniform_tree_barriers() -> Result<()> {
        for lanes in [1, 128, 1024] {
            let tree = RowTree::new(lanes)?;
            let mut b = ScalarBuilder::default();
            let scratch = tree.scratch(&mut b);
            let local = tree.scratch(&mut b);
            assert_ne!(local, scratch);
            assert_eq!(tree.scratch_bytes(), lanes * 4);
            let x = b.var();
            let y = tree.checkpoint(&mut b, local, x);
            let lane = Expr::ThreadIdx(Dim::X);
            assert!(matches!(&b.stmts[2..], [
                Stmt::StoreScalar { target, index, value },
                Stmt::LoadScalar { dest, source, index: read }
            ] if *target == ScalarMemory::Shared(local) && target == source
                && *index == lane && index == read && *value == x && *dest == y));

            let out = tree.sum(&mut b, scratch, &[x, y])?;
            let target = &ScalarMemory::Shared(scratch);
            assert!(matches!(&b.stmts[4..7], [
                Stmt::SetScalar { dest: zero, value: ScalarExpr::Constant(0.0) },
                Stmt::SetScalar { dest: first, value: a },
                Stmt::SetScalar { value: c, .. }
            ] if *a == ScalarExpr::binary(ScalarBinaryOp::AddRn, *zero, x)
                && *c == ScalarExpr::binary(ScalarBinaryOp::AddRn, *first, y)));
            let [
                Stmt::StoreScalar { value: partial, .. },
                Stmt::Barrier,
                levels @ ..,
                last,
            ] = &b.stmts[7..]
            else {
                panic!("missing reduction barrier")
            };
            assert!(
                matches!(last, Stmt::LoadScalar { dest, source, index: Expr::Const(0) }
                if source == target && *dest == out)
            );
            assert_eq!(levels.len(), 2 * usize::try_from(lanes.ilog2())?);
            for (i, level) in levels.chunks_exact(2).enumerate() {
                let stride = Expr::Const(i64::try_from(lanes >> (i + 1))?);
                let [Stmt::If { condition, body }, Stmt::Barrier] = level else {
                    panic!("missing uniform barrier")
                };
                assert_eq!(
                    *condition,
                    ScalarPredicate::IndexLt {
                        lhs: lane.clone(),
                        rhs: stride.clone()
                    }
                );
                assert!(matches!(&body.stmts[..], [
                    Stmt::LoadScalar { source, index, .. },
                    Stmt::SetScalar { .. }, Stmt::SetScalar { .. },
                    Stmt::StoreScalar { target: buffer, index: dst, value }
                ] if source == target && buffer == target && *index == lane.clone() + stride
                    && *dst == lane && value == partial));
            }
        }
        Ok(())
    }
}
