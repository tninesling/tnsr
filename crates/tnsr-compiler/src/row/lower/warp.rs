//! A complete warp owns each row. Physical lane x accumulates one partial
//! per logical lane x + 32*g before merging groups in descending tree order.
use super::*;
use crate::{
    registers::{self, RegisterPressure},
    row::RowSearch,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WarpLoads {
    #[default]
    Scalar,
    /// Caller proves 16-byte alignment of every varying input base.
    Aligned16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarpFeatures {
    pub logical_lanes: usize,
    pub items_per_lane: usize,
    pub rows_per_block: usize,
    pub vector_width: usize,
    pub shared_bytes: usize,
    pub registers: RegisterPressure,
}

pub struct WarpCandidate {
    pub features: WarpFeatures,
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub ir: TileIR,
}

#[derive(Clone, Copy)]
pub(super) struct Warp {
    rows: usize,
    pub(super) rows_per_block: usize,
    pub(super) items: usize,
    vector: bool,
}
impl Warp {
    fn column(self, k: usize) -> Expr {
        let lane = Expr::ThreadIdx(Dim::X);
        if self.vector {
            lane * 4usize + Expr::Const((k / 4 * 128 + k % 4) as i64)
        } else {
            lane + Expr::Const((32 * k) as i64)
        }
    }
    pub(super) fn guard(self, k: usize, width: usize) -> Option<ScalarPredicate> {
        (!self.vector && (k + 1) * 32 > width).then(|| ScalarPredicate::IndexLt {
            lhs: self.column(k),
            rhs: Expr::Const(width as i64),
        })
    }
    pub(super) fn index(self, layout: RowLayout, k: usize, width: usize) -> Expr {
        let row = Expr::BlockIdx(Dim::X) * self.rows_per_block + Expr::ThreadIdx(Dim::Y);
        match layout {
            RowLayout::Row => row,
            RowLayout::Column => self.column(k),
            RowLayout::Matrix => row * width + self.column(k),
            RowLayout::PeriodicRows(p) => Expr::Mod(Box::new(row), p) * width + self.column(k),
        }
    }
}

impl Emitter<'_> {
    pub(super) fn warp_load(
        &mut self,
        w: Warp,
        i: usize,
        k: usize,
        name: &str,
        layout: RowLayout,
        index: Expr,
    ) -> Result<TileVar> {
        let width = self.kernel.width;
        if w.vector {
            if k.is_multiple_of(4) {
                let rows = match layout {
                    RowLayout::Column => 1,
                    RowLayout::PeriodicRows(p) => p.min(w.rows),
                    _ => w.rows,
                };
                let values =
                    self.builder
                        .load_f32x4(name, Expr::FloorDiv(Box::new(index), 4), rows * width);
                self.packs.insert(i, values);
            }
            return Ok(self.packs.get(&i).context("missing vector group")?[k % 4]);
        }
        let src = ScalarMemory::Global(name.into());
        if let Some(cond) = w.guard(k, width) {
            let v = self.builder.value(ScalarExpr::Constant(0.));
            self.builder.when(cond, |b| {
                let x = b.load(src, index);
                b.set(v, x);
                Ok(())
            })?;
            Ok(v)
        } else {
            Ok(self.builder.load(src, index))
        }
    }
}

impl RowKernel<'_> {
    /// Discover alternatives to the shared-memory block implementation. Launch
    /// exactly the returned geometry with independent input/output allocations.
    /// Changing the number of logical lanes or packing consecutive columns into
    /// a single lane both change summation order and require explicit permission.
    pub fn discover_warps<K: Ord>(
        &self,
        rows: usize,
        mode: RowMode<'_>,
        limits: RowSearch,
        loads: WarpLoads,
        mut cost: impl FnMut(&WarpFeatures) -> K,
    ) -> Result<Vec<WarpCandidate>> {
        RowTree::new(self.lanes)?;
        ensure!(
            self.lanes >= 32
                && (1..=1 << 24).contains(&self.width)
                && (1..=i32::MAX as usize).contains(&rows)
                && self.width.checked_mul(rows).is_some(),
            "invalid warp geometry"
        );
        let outputs: Vec<_> = self.outputs.iter().map(|o| o.1).collect();
        ensure!(
            schedule(self.ops, &outputs)?.len() > 1,
            "warp search requires a reduction"
        );
        let mut candidates = vec![];
        // A second grouping is useful when fewer partials can be kept live.
        let alternative = (limits.allow_tree_change && self.lanes != 32).then_some(32);
        for lanes in std::iter::once(self.lanes).chain(alternative) {
            let items = self.width.div_ceil(lanes) * (lanes / 32);
            if items > limits.max_items_per_lane {
                continue;
            }
            let kernel = Self { lanes, ..*self };
            for vector in [false, true] {
                if vector
                    && !(limits.allow_tree_change
                        && loads == WarpLoads::Aligned16
                        && lanes == 32
                        && self.width.is_multiple_of(128)
                        && self.inputs.iter().all(|&(_, ty)| ty == DType::F32))
                {
                    continue;
                }
                for rows_per_block in [1, 2, 4, 8] {
                    if !rows.is_multiple_of(rows_per_block)
                        || rows_per_block * 32 > limits.max_threads
                    {
                        continue;
                    }
                    let warp = Warp {
                        rows,
                        rows_per_block,
                        items,
                        vector,
                    };
                    let ir = kernel.lower_impl(mode, Scratch::Original, Some(warp))?;
                    if ir.shared_mem_bytes > limits.max_shared_bytes {
                        continue;
                    }
                    let features = WarpFeatures {
                        logical_lanes: lanes,
                        items_per_lane: items,
                        rows_per_block,
                        vector_width: if vector { 4 } else { 1 },
                        shared_bytes: ir.shared_mem_bytes,
                        registers: registers::estimate(&ir)?,
                    };
                    candidates.push((
                        cost(&features),
                        WarpCandidate {
                            features,
                            grid: (u32::try_from(rows / rows_per_block)?, 1, 1),
                            block: (32, u32::try_from(rows_per_block)?, 1),
                            ir,
                        },
                    ));
                }
            }
        }
        ensure!(
            !candidates.is_empty(),
            "no warp schedule fits the supplied limits"
        );
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(candidates.into_iter().map(|(_, c)| c).collect())
    }
}
