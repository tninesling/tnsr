//! Per-thread register pressure proxy for lowered matrix and row programs.
//!
//! Count named data values from first assignment to last use, including both
//! ends of an instruction. A value used across a loop entry stays live through
//! its back edge. Shared allocations, indices, predicates, addresses, unnamed
//! scalar temporaries and backend register allocation are outside this model.
//! Use this signal to rank candidates, never to reject launches or predict spills.

use crate::tile::{
    Block, DType, MatMulFragmentLoad, MatMulPlan, MatMulSchedule, ScalarExpr, ScalarPredicate,
    Stmt, TileIR, TileLayout, TileVar,
};
use anyhow::{Result, bail};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegisterPressure {
    /// Peak simultaneous 32-bit payload words, including GEMM operand fragments.
    pub peak_words: usize,
    /// Largest individual accumulator on a computing lane.
    pub accumulator_words: usize,
    /// Largest GEMM operand working set. Component maxima need not coincide.
    pub operand_words: usize,
}

/// Estimate an already lowered kernel. Opaque operations require their own
/// lowering first. A shared pipeline stage does not replicate register tiles.
pub fn estimate(ir: &TileIR) -> Result<RegisterPressure> {
    ir.validate_layouts()?;
    let mut scan = Scan::default();
    scan.block(&ir.body)?;
    for (var, (first, last)) in scan.ranges {
        let words = width(scan.layouts.get(&var));
        scan.events[first].begin += words;
        scan.events[last].end += words;
    }
    let mut live = 0;
    for event in scan.events {
        live += event.begin;
        scan.report.peak_words = scan.report.peak_words.max(live + event.operands);
        live -= event.end;
    }
    Ok(scan.report)
}

fn width(layout: Option<&TileLayout>) -> usize {
    match layout {
        None | Some(TileLayout::ThreadScalar) => 1,
        Some(TileLayout::Shared(_)) => 0,
        Some(TileLayout::ThreadArray { elements }) => *elements,
        Some(TileLayout::WarpAccumulator {
            warp_fragments: (m, n),
            ..
        }) => 8 * m * n,
        Some(explicit) => explicit.explicit_bf16_mma_elements(),
    }
}

// Mirror one K step of the scalar, WMMA and direct MMA emitters. The
// scalar 4x4 outer product holds all eight inputs, other scalar schedules
// consume one pair at a time. TF32x3 splits one A/B pair into hi/lo terms.
fn operands(s: &MatMulSchedule, explicit: bool) -> usize {
    if s.plan == MatMulPlan::ScalarF32 {
        return if s.register_thread_tile() == Some((4, 4)) {
            8
        } else {
            2
        };
    }
    let (m, n) = s.warp_fragments;
    let right = if explicit || s.fragment_load == MatMulFragmentLoad::StreamB {
        1
    } else {
        n
    };
    let words = if s.operand_dtype == DType::F16 { 8 } else { 4 };
    (m + right) * words
        + if s.plan == MatMulPlan::TensorCoreTf32x3 {
            16
        } else {
            0
        }
}

#[derive(Default)]
struct Event {
    begin: usize,
    end: usize,
    operands: usize,
}

#[derive(Default)]
struct Scan {
    layouts: HashMap<TileVar, TileLayout>,
    ranges: HashMap<TileVar, (usize, usize)>,
    events: Vec<Event>,
    report: RegisterPressure,
}

impl Scan {
    fn touch(&mut self, var: TileVar) {
        let pc = self.events.len() - 1;
        self.ranges.entry(var).or_insert((pc, pc)).1 = pc;
    }

    fn predicate(&mut self, predicate: &ScalarPredicate) {
        if let ScalarPredicate::Equal { lhs, rhs } = predicate {
            self.expr(lhs);
            self.expr(rhs);
        }
    }

    fn expr(&mut self, value: &ScalarExpr) {
        match value {
            ScalarExpr::Constant(_) => (),
            ScalarExpr::Var(var) => self.touch(*var),
            ScalarExpr::Unary { value, .. } => self.expr(value),
            ScalarExpr::Binary { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            ScalarExpr::Select {
                condition,
                then_value,
                else_value,
            } => {
                self.predicate(condition);
                self.expr(then_value);
                self.expr(else_value);
            }
        }
    }

    fn block(&mut self, block: &Block) -> Result<()> {
        use Stmt::*;
        for stmt in &block.stmts {
            let pc = self.events.len();
            self.events.push(Event::default());
            match stmt {
                AllocTile { var, layout, .. } => {
                    self.layouts.insert(*var, *layout);
                }
                ViewSharedArena { dest, layout, .. } | AliasShared { dest, layout, .. } => {
                    self.layouts.insert(*dest, TileLayout::Shared(*layout));
                }
                MatMul { dest, schedule, .. } => {
                    self.touch(*dest);
                    let layout = self.layouts.get(dest);
                    let words =
                        operands(schedule, layout.is_some_and(|l| l.is_explicit_bf16_mma()));
                    self.report.accumulator_words =
                        self.report.accumulator_words.max(width(layout));
                    self.report.operand_words = self.report.operand_words.max(words);
                    self.events[pc].operands = words;
                }
                Add { dest, a, b }
                | Sub { dest, a, b }
                | Mul { dest, a, b }
                | Div { dest, a, b }
                | Gt { dest, a, b }
                | Mask {
                    dest,
                    values: a,
                    condition: b,
                } => {
                    self.touch(*a);
                    self.touch(*b);
                    self.touch(*dest);
                }
                ConvertLayout { dest, src, .. }
                | ExtractRegister { dest, src, .. }
                | Neg { dest, src }
                | Exp { dest, src }
                | Log { dest, src }
                | Sqrt { dest, src }
                | Relu { dest, src }
                | WarpReduce { dest, src, .. }
                | WarpBroadcastLeader { dest, src } => {
                    self.touch(*src);
                    self.touch(*dest);
                }
                LoadGlobalF32x4 { dests, .. } | StoreGlobalF32x4 { values: dests, .. } => {
                    for &var in dests {
                        self.touch(var);
                    }
                }
                SetScalar { dest, value } => {
                    self.expr(value);
                    self.touch(*dest);
                }
                Load { dest, .. }
                | LoadScalar { dest, .. }
                | LoadGlobalPredicated { dest, .. }
                | Zero { tile: dest } => self.touch(*dest),
                Store { src, .. }
                | StoreScalar { value: src, .. }
                | StoreGlobalPredicated { src, .. }
                | StoreAccumulatorWindow { src, .. }
                | StoreBf16MmaCoalesced { src, .. } => self.touch(*src),
                If { condition, body } => {
                    self.predicate(condition);
                    self.block(body)?;
                }
                ForLoop { carries, body, .. } => {
                    for carry in carries {
                        self.expr(&carry.initial);
                        self.touch(carry.var);
                    }
                    self.block(body)?;
                    for (first, last) in self.ranges.values_mut() {
                        if *first <= pc && *last > pc {
                            *last = self.events.len() - 1;
                        }
                    }
                }
                // LoadSharedToReg only aliases a shared tile for MatMul.
                Barrier
                | BoundsCheck { .. }
                | LetIndex { .. }
                | LoadIndex { .. }
                | AllocSharedArena { .. }
                | LoadGlobalToSharedPredicated { .. }
                | AsyncCopy { .. }
                | AsyncCommit
                | AsyncWait
                | SelectSharedStage { .. }
                | LoadSharedToReg { .. } => (),
                _ => bail!(
                    "unsupported instruction in register estimate at statement {pc}: {stmt:?}"
                ),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::{Precision, RowKernel, RowLayout, RowOp};
    use crate::tensor::ReduceOp;
    use crate::tile::{
        Expr, MatMulCapabilities, MatMulLayout, MatMulPrecision, ScalarBuilder, TileIRBuilder,
    };

    #[test]
    fn matrix_counts_accumulator_and_one_k_step() -> Result<()> {
        let mut s = MatMulSchedule::select_for_dtype(
            2048,
            512,
            512,
            DType::BF16,
            MatMulCapabilities {
                tf32: true,
                f16: true,
                bf16: true,
            },
            MatMulPrecision::NativeHalf,
        );
        let t = s.block_tile;
        let mut b = TileIRBuilder::new();
        b.start_kernel("gemm");
        let a = b.alloc_shared_layout(s.operand_dtype, t.m, t.k, s.operand_layouts.0);
        let rhs = b.alloc_shared_layout(s.operand_dtype, t.k, t.n, s.operand_layouts.1);
        let out = b.alloc_fragment(DType::F32, t.m, t.n, s);
        b.zero(out);
        b.matmul(out, a, rhs, MatMulLayout::NN, s);
        let pressure = estimate(&b.finish())?;
        let (m, n) = s.warp_fragments;
        assert_eq!(pressure.accumulator_words, 8 * m * n);
        assert_eq!(pressure.operand_words, 4 * (m + n));
        assert_eq!(pressure.peak_words, 8 * m * n + 4 * (m + n));
        s.warp_fragments = (2, 4);
        assert_eq!(operands(&s, false), 24);
        s.fragment_load = MatMulFragmentLoad::StreamB;
        assert_eq!(operands(&s, false), 12);
        Ok(())
    }

    #[test]
    fn streaming_row_avoids_holding_all_columns() -> Result<()> {
        let kernel = RowKernel {
            name: "sum",
            width: 2048,
            lanes: 128,
            ops: &[
                RowOp::Input {
                    slot: 0,
                    layout: RowLayout::Matrix,
                },
                RowOp::Reduce(ReduceOp::Sum, 0),
            ],
            precision: &[Precision::Ordinary; 2],
            inputs: &[("x", DType::F32)],
            outputs: &[("sum", 1, RowLayout::Row)],
        };
        let ordered = estimate(&kernel.lower()?)?;
        let streamed = estimate(&kernel.lower_streamed(&[DType::F32])?)?;
        assert!(ordered.peak_words >= 16);
        assert!(streamed.peak_words < ordered.peak_words);
        assert_eq!(streamed.operand_words, 0);
        Ok(())
    }

    #[test]
    fn invariant_lives_through_loop_but_dead_values_expire() -> Result<()> {
        let mut b = ScalarBuilder::default();
        let invariant = b.value(ScalarExpr::Constant(1.));
        b.fold("i".into(), Expr::Const(4), vec![], |b, _| {
            b.value(invariant.into());
            let a = b.value(ScalarExpr::Constant(2.));
            b.value(a.into());
            Ok(())
        })?;
        let ir = TileIR {
            kernel_name: "loop".into(),
            params: vec![],
            body: Block { stmts: b.stmts },
            shared_mem_bytes: 0,
        };
        // The loop's second copy overlaps the invariant but not the first copy.
        assert_eq!(estimate(&ir)?.peak_words, 3);
        Ok(())
    }
}
