//! Inline pure scalar operands into an existing scheduled contraction. Replace
//! only guarded synchronous global-to-shared reads. Operand stores retain
//! the original BF16 rounding boundary and out-of-domain lanes write zero.
use super::super::{
    Expr, KernelParam, MatMulPlan, MatMulRegion, ScalarBuilder, ScalarExpr, ScalarMemory,
    ScalarPredicate, Stmt, TileGraph, TileIR,
    indexed_fusion::{Op, Program, lower_element},
};
use anyhow::{Result, ensure};

impl MatMulRegion {
    /// Programs compute one logical element of each matrix, with their own
    /// physical input maps. Bind inputs in order of appearance, left then right.
    pub fn lower_with_producers(&self, programs: &[Program; 2]) -> Result<TileIR> {
        let s = self.schedule;
        ensure!(
            s.plan == MatMulPlan::TensorCoreBF16
                && s.pipeline_stages == 1
                && !s.reuse_shared_memory
                && self.epilogue_operations.is_empty()
                && self.inputs.len() == 2
                && self.outputs.len() == 1
                && self.inputs[0].value == self.lhs_value
                && self.inputs[1].value == self.rhs_value
                && self
                    .inputs
                    .iter()
                    .all(|i| i.tensor.shape == i.source_shape && i.tensor.access.is_identity()),
            "producer loading requires ordinary unaliased synchronous BF16 staging"
        );
        let mut ir = TileGraph::lower_matmul_region(self, 0)?;
        let mut params = Vec::new();
        for (i, program) in programs.iter().enumerate() {
            ensure!(
                program.output_shape()? == self.inputs[i].source_shape,
                "producer shape mismatch"
            );
            for op in &program.ops {
                if let Op::Input(slot) = op {
                    params.push(KernelParam {
                        name: format!("p{i}_input_{}", slot.value.0),
                        dtype: slot.tensor.dtype,
                        is_input: true,
                    });
                }
            }
        }
        params.extend(ir.params.into_iter().filter(|p| !p.is_input));
        ir.params = params;
        // Standard one-stage schedules allocate all scalar/fragment IDs at
        // top level. Keep the new scalar temporaries disjoint from those IDs.
        let next = ir
            .body
            .stmts
            .iter()
            .filter_map(|s| match s {
                Stmt::AllocTile { var, .. } => Some(var.0 + 1),
                _ => None,
            })
            .max()
            .unwrap_or_default();
        let mut b = ScalarBuilder::starting_at(next);
        let mut loaded = [false; 2];
        for stmt in &mut ir.body.stmts {
            let Stmt::ForLoop { body, .. } = stmt else {
                continue;
            };
            for op in std::mem::take(&mut body.stmts) {
                let Stmt::LoadGlobalToSharedPredicated {
                    dest,
                    src_param,
                    element_index,
                    row,
                    col,
                    tile_row,
                    tile_col,
                    layout,
                } = op
                else {
                    b.stmts.push(op);
                    continue;
                };
                let (i, shared) = match src_param.as_str() {
                    "input_0" => (0, s.operand_layouts.0),
                    "input_1" => (1, s.operand_layouts.1),
                    _ => anyhow::bail!("unknown staging input"),
                };
                ensure!(
                    !shared.column_major && shared.xor_mask == 0,
                    "unsupported staging layout"
                );
                let v = b.value(ScalarExpr::Constant(0.0));
                let valid = |lhs, rhs| ScalarPredicate::IndexLt {
                    lhs,
                    rhs: Expr::Const(rhs),
                };
                let rows = i64::try_from(layout.rows)?;
                let cols = i64::try_from(layout.cols)?;
                b.when(valid(row, rows), |b| {
                    b.when(valid(col, cols), |b| {
                        let x =
                            lower_element(&programs[i], b, element_index, None, &format!("p{i}_"))?;
                        b.set(v, x);
                        Ok(())
                    })
                })?;
                b.store(
                    ScalarMemory::Shared(dest),
                    tile_row * shared.row_stride + tile_col,
                    v,
                );
                loaded[i] = true;
            }
            body.stmts = std::mem::take(&mut b.stmts);
        }
        ensure!(loaded == [true, true], "missing operand stage");
        ir.validate_layouts()?;
        Ok(ir)
    }
}
