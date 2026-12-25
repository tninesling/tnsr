//! Emit one block or one warp per row. All lanes participate in each tree.
//! A uniform barrier must separate a broadcast from reuse of its storage.
pub(crate) mod warp;
use super::{RowLayout, RowMode, RowOp, RowStage, Scratch, schedule};
use crate::tensor::{BinaryOp, ReduceOp};
use crate::tile::{
    Block, DType, Dim, Expr, KernelParam, ScalarBinaryOp, ScalarBuilder, ScalarExpr, ScalarMemory,
    ScalarPredicate, TileIR, TileVar, row_tree::RowTree,
};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use warp::Warp;

/// Numerical policy attached by the caller after checking the original plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    Ordinary,
    /// Preserve the original add/subtract/multiply rounding.
    Rounded,
    /// Additionally round-trip the result through private shared storage.
    Checkpoint,
    /// Leave the expression inside its consumer to preserve contraction.
    Inline,
}

/// Lower a scheduled program to an unrolled block. The caller launches one
/// block of `lanes` threads per row, with exactly `width` contiguous columns.
/// Inputs are ordered by slot. Outputs are full matrices or per-row scalars.
pub struct RowKernel<'a> {
    pub name: &'a str,
    pub width: usize,
    pub lanes: usize,
    pub ops: &'a [RowOp],
    pub precision: &'a [Precision],
    pub inputs: &'a [(&'a str, DType)],
    pub outputs: &'a [(&'a str, usize, RowLayout)],
}

fn binary(op: BinaryOp, policy: Precision) -> ScalarBinaryOp {
    if matches!(policy, Precision::Rounded | Precision::Checkpoint) {
        match op {
            BinaryOp::Add => return ScalarBinaryOp::AddRn,
            BinaryOp::Sub => return ScalarBinaryOp::SubRn,
            BinaryOp::Mul => return ScalarBinaryOp::MulRn,
            BinaryOp::Div => {}
        }
    }
    ScalarBinaryOp::Arithmetic(op)
}

struct Emitter<'a> {
    kernel: &'a RowKernel<'a>,
    tree: RowTree,
    mode: RowMode<'a>,
    storage: Scratch,
    reductions: usize,
    warp: Option<Warp>,
    packs: HashMap<usize, [TileVar; 4]>,
    builder: ScalarBuilder,
    scratch: Vec<TileVar>,
    checkpoint: Option<TileVar>,
    values: Vec<Vec<ScalarExpr>>,
    literals: HashMap<u32, TileVar>,
}

impl RowKernel<'_> {
    /// Round lane additions explicitly, with independent storage per reduction.
    pub fn lower(&self) -> Result<TileIR> {
        self.lower_scheduled(RowMode::Ordered, Scratch::Original)
    }

    /// Fold columns into lane accumulators as they are produced. The caller
    /// must allow ordinary arithmetic (including contraction) for the sums.
    /// The shared tree is reused across reductions. Only output stores narrow.
    pub fn lower_streamed(&self, output_types: &[DType]) -> Result<TileIR> {
        self.lower_scheduled(RowMode::Streamed(output_types), Scratch::Original)
    }

    pub(super) fn lower_scheduled(&self, mode: RowMode<'_>, storage: Scratch) -> Result<TileIR> {
        self.lower_impl(mode, storage, None)
    }

    fn lower_impl(
        &self,
        mode: RowMode<'_>,
        storage: Scratch,
        warp: Option<Warp>,
    ) -> Result<TileIR> {
        let ordered_types;
        let output_types = match mode {
            RowMode::Ordered => {
                ordered_types = vec![DType::F32; self.outputs.len()];
                ordered_types.as_slice()
            }
            RowMode::Streamed(types) => types,
        };
        ensure!(
            output_types.len() == self.outputs.len()
                && output_types
                    .iter()
                    .all(|t| matches!(t, DType::F32 | DType::BF16)),
            "expected one F32 or BF16 storage type per row output"
        );
        let tree = RowTree::new(self.lanes)?;
        ensure!(
            self.width > 0
                && (warp.is_some() || self.width.is_multiple_of(self.lanes))
                && self.width <= (1 << 24),
            "row width must be a positive whole number of lane groups and exactly representable"
        );
        ensure!(
            self.ops.len() == self.precision.len(),
            "missing row precision policy"
        );
        let ids = self.outputs.iter().map(|o| o.1).collect::<Vec<_>>();
        let mut stages = schedule(self.ops, &ids)?;
        let mut needs_checkpoint = false;
        for i in stages.iter().flat_map(|s| {
            s.uniform
                .iter()
                .chain(&s.varying)
                .copied()
                .chain(s.reduction)
        }) {
            match (self.ops[i], self.precision[i]) {
                (_, Precision::Ordinary) => (),
                (RowOp::Alias(_), _) => anyhow::bail!("row aliases cannot change rounding policy"),
                (_, Precision::Checkpoint) => needs_checkpoint = true,
                (RowOp::Binary(..), Precision::Rounded | Precision::Inline)
                | (RowOp::Unary(..) | RowOp::Constant(_), Precision::Inline) => (),
                _ => anyhow::bail!("invalid precision policy for row operation {i}"),
            }
        }
        for &(_, id, layout) in self.outputs {
            ensure!(
                matches!(layout, RowLayout::Row | RowLayout::Matrix),
                "row outputs must be full matrices or row scalars"
            );
            ensure!(
                layout != RowLayout::Row || !stages.iter().any(|s| s.varying.contains(&id)),
                "cannot compact a varying row output"
            );
        }
        let mut builder = ScalarBuilder::default();
        let reductions = stages.len() - 1;
        let buffers = if warp.is_some() {
            0
        } else {
            match (storage, mode) {
                (Scratch::Original, RowMode::Ordered) => reductions,
                (Scratch::Alternate, _) => reductions.min(2),
                _ => reductions.min(1),
            }
        };
        let scratch: Vec<_> = (0..buffers).map(|_| tree.scratch(&mut builder)).collect();
        let slots = warp.map_or(self.lanes, |w| w.rows_per_block * 32);
        let checkpoint = needs_checkpoint.then(|| builder.shared(1, slots, DType::F32));
        let shared_mem_bytes = scratch.len() * tree.scratch_bytes()
            + usize::from(needs_checkpoint) * slots * size_of::<f32>();
        let mut emitter = Emitter {
            warp,
            packs: HashMap::new(),
            kernel: self,
            tree,
            mode,
            storage,
            reductions,
            builder,
            scratch,
            checkpoint,
            values: vec![vec![]; self.ops.len()],
            literals: HashMap::new(),
        };
        order_loads(self.ops, &mut stages);
        for (index, stage) in stages.iter().enumerate() {
            emitter.stage(index, stage)?;
        }
        emitter.store_rows()?;
        let params = self
            .inputs
            .iter()
            .map(|&(name, dtype)| KernelParam {
                name: name.into(),
                dtype,
                is_input: true,
            })
            .chain(
                self.outputs
                    .iter()
                    .zip(output_types)
                    .map(|(&(name, _, _), &dtype)| KernelParam {
                        name: name.into(),
                        dtype,
                        is_input: false,
                    }),
            )
            .collect();
        let ir = TileIR {
            kernel_name: self.name.into(),
            params,
            body: Block {
                stmts: emitter.builder.stmts,
            },
            shared_mem_bytes,
        };
        ir.validate_layouts()?;
        Ok(ir)
    }
}

/// Reorder independent loads only. Leave arithmetic in the original SSA order.
fn order_loads(ops: &[RowOp], stages: &mut [RowStage]) {
    // Hoist literals used by multiple stages once. Intern by bits to preserve signed zero.
    let mut seen = HashMap::new();
    let mut hoist = Vec::new();
    for (index, stage) in stages.iter_mut().enumerate() {
        stage.uniform.sort_by_key(|&i| match ops[i] {
            RowOp::Input { slot, .. } => slot,
            _ => usize::MAX,
        });
        stage.uniform.retain(|&i| {
            if let RowOp::Constant(f) = ops[i]
                && let Some(before) = seen.insert(f.to_bits(), index)
                && before != index
            {
                hoist.push(i);
                return false;
            }
            true
        });
        // Delay column parameters until their first use and issue them together.
        let mut varying = Vec::new();
        let mut columns = Vec::new();
        for &i in &stage.varying {
            match ops[i] {
                RowOp::Input {
                    layout: RowLayout::Column,
                    ..
                } => columns.push(i),
                RowOp::Alias(_) => (),
                _ => varying.push(i),
            }
        }
        if !columns.is_empty() {
            let uses_column = |mut i: usize| {
                while let RowOp::Alias(x) = ops[i] {
                    i = x;
                }
                columns.contains(&i)
            };
            let at = varying
                .iter()
                .position(|&i| match ops[i] {
                    RowOp::Unary(_, x) => uses_column(x),
                    RowOp::Binary(_, x, y) => uses_column(x) || uses_column(y),
                    _ => false,
                })
                .unwrap_or(varying.len());
            varying.splice(at..at, columns);
        }
        stage.varying = varying;
    }
    stages[0].uniform.extend(hoist);
}

impl Emitter<'_> {
    fn literal(&mut self, f: f32) -> TileVar {
        *self
            .literals
            .entry(f.to_bits())
            .or_insert_with(|| self.builder.value(ScalarExpr::Constant(f)))
    }

    fn index(&self, layout: RowLayout, k: usize, share_column: bool) -> Expr {
        if let Some(w) = self.warp {
            return w.index(layout, k, self.kernel.width);
        }
        let lane = Expr::ThreadIdx(Dim::X);
        let offset = Expr::Const((k * self.kernel.lanes) as i64);
        let row = Expr::BlockIdx(Dim::X);
        // Stream contiguous lanes from a common base unless the same column
        // expression can be shared across distinct row maps.
        if layout == RowLayout::Matrix && matches!(self.mode, RowMode::Streamed(_)) && !share_column
        {
            return row * self.kernel.width + lane + offset;
        }
        let col = lane + offset;
        match layout {
            RowLayout::Row => row,
            RowLayout::Column => col,
            RowLayout::Matrix => row * self.kernel.width + col,
            RowLayout::PeriodicRows(period) => {
                Expr::Mod(Box::new(row), period) * self.kernel.width + col
            }
        }
    }

    fn get(&self, mut i: usize, k: usize) -> Result<ScalarExpr> {
        while let RowOp::Alias(source) = self.kernel.ops[i] {
            i = source;
        }
        let v = &self.values[i];
        v.get(if v.len() == 1 { 0 } else { k })
            .cloned()
            .context("unavailable row value")
    }

    fn register(&self, i: usize, k: usize) -> Result<TileVar> {
        let ScalarExpr::Var(v) = self.get(i, k)? else {
            anyhow::bail!("inline expression needs an arithmetic consumer")
        };
        Ok(v)
    }

    fn save(&mut self, i: usize, mut v: TileVar) -> Result<()> {
        if self.kernel.precision[i] == Precision::Checkpoint {
            let scratch = self.checkpoint.context("missing row checkpoint storage")?;
            if self.warp.is_some() {
                let lane = Expr::ThreadIdx(Dim::Y) * 32usize + Expr::ThreadIdx(Dim::X);
                self.builder
                    .store(ScalarMemory::Shared(scratch), lane.clone(), v);
                v = self.builder.load(ScalarMemory::Shared(scratch), lane);
            } else {
                v = self.tree.checkpoint(&mut self.builder, scratch, v);
            }
        }
        self.values[i].push(v.into());
        Ok(())
    }

    fn emit(&mut self, i: usize, k: usize, share_column: bool) -> Result<()> {
        let policy = self.kernel.precision[i];
        let expr = match self.kernel.ops[i] {
            RowOp::Input { slot, layout } => {
                let &(name, dtype) = self.kernel.inputs.get(slot).context("unknown row input")?;
                ensure!(
                    matches!(dtype, DType::F32 | DType::BF16),
                    "unsupported row input storage"
                );
                let index = self.index(layout, k, share_column);
                let v = match self.warp {
                    Some(w) if layout != RowLayout::Row => {
                        self.warp_load(w, i, k, name, layout, index)?
                    }
                    _ => self.builder.load(ScalarMemory::Global(name.into()), index),
                };
                return self.save(i, v);
            }
            RowOp::Constant(f) if policy == Precision::Inline => ScalarExpr::Constant(f),
            RowOp::Constant(f) => {
                let v = self.literal(f);
                return self.save(i, v);
            }
            RowOp::Unary(op, x) => ScalarExpr::unary(op, self.get(x, k)?),
            RowOp::Binary(op, x, y) => {
                ScalarExpr::binary(binary(op, policy), self.get(x, k)?, self.get(y, k)?)
            }
            RowOp::Alias(_) => return Ok(()),
            RowOp::Reduce(..) => anyhow::bail!("unexpected nested collective"),
        };
        if policy == Precision::Inline {
            self.values[i].push(expr);
            return Ok(());
        }
        let v = self.builder.value(expr);
        self.save(i, v)
    }

    fn stage(&mut self, index: usize, stage: &RowStage) -> Result<()> {
        for &i in &stage.uniform {
            self.emit(i, 0, false)?;
        }
        let count = self.kernel.width / self.kernel.lanes;
        let reduction = match stage.reduction {
            Some(id) => {
                let RowOp::Reduce(kind, src) = self.kernel.ops[id] else {
                    anyhow::bail!("invalid row collective")
                };
                Some((id, kind, src))
            }
            None => None,
        };
        // The ordered block sum consumes its inputs afterwards. All other
        // reductions update one partial per logical group as values arrive.
        let mut groups = vec![];
        let partial = reduction.and_then(|(_, kind, src)| {
            let (init, op) = match (kind, self.mode) {
                (ReduceOp::Max, _) => (f32::NEG_INFINITY, ScalarBinaryOp::Max),
                (_, RowMode::Streamed(_)) => (0., ScalarBinaryOp::Arithmetic(BinaryOp::Add)),
                (_, RowMode::Ordered) if self.warp.is_some() => (0., ScalarBinaryOp::AddRn),
                _ => return None,
            };
            let n = self.warp.map_or(1, |_| self.kernel.lanes / 32);
            groups = (0..n)
                .map(|_| self.builder.value(ScalarExpr::Constant(init)))
                .collect();
            Some((src, op))
        });
        let mut stores = Vec::new();
        if stage.reduction.is_none() {
            for &(name, id, layout) in self.kernel.outputs {
                if layout == RowLayout::Matrix {
                    stores.push((id, name));
                }
            }
            stores.sort_by_key(|s| s.0);
        }
        let share_column = stage.varying.iter().any(|&i| {
            matches!(
                self.kernel.ops[i],
                RowOp::Input {
                    layout: RowLayout::PeriodicRows(_) | RowLayout::Column,
                    ..
                }
            )
        });
        let count = self.warp.map_or(count, |w| w.items);
        for k in 0..count {
            for &i in &stage.varying {
                self.emit(i, k, share_column)?;
            }
            let guard = self.warp.and_then(|w| w.guard(k, self.kernel.width));
            if let Some((src, op)) = partial {
                let acc = groups[k % groups.len()];
                let update = ScalarExpr::binary(op, acc, self.register(src, k)?);
                if let Some(cond) = guard.clone() {
                    self.builder.when(cond, |b| {
                        b.set(acc, update);
                        Ok(())
                    })?;
                } else {
                    self.builder.set(acc, update)
                }
            }
            for &(id, name) in &stores {
                let addr = self.index(RowLayout::Matrix, k, false);
                let value = self.register(id, k)?;
                let write = |b: &mut ScalarBuilder| {
                    b.store(ScalarMemory::Global(name.into()), addr, value);
                    Ok(())
                };
                if let Some(cond) = guard.clone() {
                    self.builder.when(cond, write)?
                } else {
                    write(&mut self.builder)?
                }
            }
        }
        if let Some((id, op, src)) = reduction {
            let tree_op = if op == ReduceOp::Mean {
                ReduceOp::Sum
            } else {
                op
            };
            let mut v = if self.warp.is_some() {
                self.builder.warp_merge(&mut groups, tree_op)?
            } else {
                let scratch = self.scratch[index % self.scratch.len()];
                if let Some(&acc) = groups.first() {
                    if self.storage == Scratch::Original {
                        self.tree
                            .reduce_partial(&mut self.builder, scratch, acc, tree_op)?
                    } else {
                        self.tree
                            .reduce_to_shared(&mut self.builder, scratch, acc, tree_op)?;
                        self.builder
                            .load(ScalarMemory::Shared(scratch), Expr::Const(0))
                    }
                } else {
                    let inputs = (0..count)
                        .map(|k| self.register(src, k))
                        .collect::<Result<Vec<_>>>()?;
                    self.tree.sum(&mut self.builder, scratch, &inputs)?
                }
            };
            // All lanes must finish reading slot zero before it can be
            // overwritten. With alternating slots the next tree provides
            // that fence before this slot is used again.
            if self.storage == Scratch::Reuse && index + 1 < self.reductions {
                self.builder.barrier();
            }
            if op == ReduceOp::Mean {
                let divisor = self.literal(self.kernel.width as f32);
                v = self.builder.value(ScalarExpr::binary(
                    ScalarBinaryOp::Arithmetic(BinaryOp::Div),
                    v,
                    divisor,
                ));
            }
            self.save(id, v)?;
        }
        Ok(())
    }

    fn store_rows(&mut self) -> Result<()> {
        let mut stores = Vec::new();
        for &(name, id, layout) in self.kernel.outputs {
            if layout == RowLayout::Row {
                stores.push((name, self.register(id, 0)?));
            }
        }
        if !stores.is_empty() {
            let row = self.index(RowLayout::Row, 0, false);
            self.builder.when(
                ScalarPredicate::IndexLt {
                    lhs: Expr::ThreadIdx(Dim::X),
                    rhs: Expr::Const(1),
                },
                |b| {
                    for (name, v) in stores {
                        b.store(ScalarMemory::Global(name.into()), row.clone(), v);
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }
}
