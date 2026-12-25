//! Backend lowering for general scalar arithmetic, memory, predicates, and folds.
//! No normalization or attention semantics are present in this module.
use super::*;
use crate::ptx::types::Pred;
use crate::tensor::{BinaryOp, ReduceOp, UnaryOp};
use crate::tile::{ScalarBinaryOp, ScalarExpr, ScalarMemory, ScalarPredicate, ScalarRounding};

pub(super) fn lower_scalar_stmt<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    stmt: &Stmt,
) {
    match stmt {
        Stmt::LoadByte {
            dest,
            source,
            index,
            ..
        }
        | Stmt::LoadBits {
            dest,
            source,
            index,
            ..
        } => {
            let offset = lower_expr(func, ctx, index);
            let addr = func.add_u64_register();
            func.add_inst(Inst::add_u64(
                addr.clone(),
                ctx.param_ptrs[source].clone(),
                offset,
            ));
            let src = func.add_i32_register();
            func.add_inst(Inst::LdGlobalByte {
                dst: src.clone(),
                addr,
                signed: matches!(stmt, Stmt::LoadByte { signed: true, .. }),
            });
            if let Stmt::LoadBits { shift, bits, .. } = stmt {
                // The extracted value is at most 255, so the regular byte
                // conversion from a signed register is exact.
                func.add_inst(Inst::BfeU32 {
                    dst: src.clone(),
                    src: src.clone(),
                    shift: *shift,
                    bits: *bits,
                });
            }
            let dst = ctx.get_or_alloc_reg(func, *dest);
            func.add_inst(Inst::ConvertF32I32 { dst, src });
        }
        Stmt::StoreByte {
            target,
            index,
            value,
        } => {
            let offset = lower_expr(func, ctx, index);
            let addr = func.add_u64_register();
            func.add_inst(Inst::add_u64(
                addr.clone(),
                ctx.param_ptrs[target].clone(),
                offset,
            ));
            let src = ctx.get_or_alloc_reg(func, *value);
            let code = func.add_i32_register();
            func.add_inst(Inst::RoundI32F32 {
                dst: code.clone(),
                src,
            });
            func.add_inst(Inst::StGlobalByte { src: code, addr });
        }
        Stmt::StoreFp8x4 {
            target,
            index,
            values,
            e5m2,
        } => {
            let word = lower_expr(func, ctx, index);
            let offset = multiply_u64(func, word, size_of::<u32>());
            let addr = func.add_u64_register();
            func.add_inst(Inst::add_u64(
                addr.clone(),
                ctx.param_ptrs[target].clone(),
                offset,
            ));
            let inputs = values.map(|v| ctx.get_or_alloc_reg(func, v));
            let src = func.pack_fp8x4(inputs, *e5m2);
            func.add_inst(Inst::StGlobalB32 { addr, src });
        }
        Stmt::RoundScalar { dest, src, mode } => {
            let src = ctx.get_or_alloc_reg(func, *src);
            let dst = ctx.get_or_alloc_reg(func, *dest);
            match mode {
                ScalarRounding::Fp8(format) => {
                    func.round_fp8(dst, src, *format == tnsr_core::fp8::Fp8Format::E5M2);
                }
                ScalarRounding::F16 => {
                    let half = func.add_f16_register();
                    func.add_inst(Inst::convert_f16_f32(half.clone(), src));
                    func.add_inst(Inst::convert_f32_f16(dst, half));
                }
                ScalarRounding::Trunc => func.add_inst(Inst::TruncF32 { dst, src }),
                ScalarRounding::NearestAway => round_nearest_away(func, dst, src),
            }
        }
        Stmt::SetScalar { dest, value } => {
            let value = expression(func, ctx, value);
            let dest = ctx.get_or_alloc_reg(func, *dest);
            func.add_inst(Inst::mov_f32(dest, value));
        }
        Stmt::LoadScalar {
            dest,
            source,
            index,
        } => {
            let offset = lower_expr(func, ctx, index);
            let dest = ctx.get_or_alloc_reg(func, *dest);
            match source {
                ScalarMemory::Global(param) => {
                    let value = load_param_f32_at(func, ctx, param, offset);
                    func.add_inst(Inst::mov_f32(dest, value));
                }
                ScalarMemory::Shared(tile) => {
                    let dtype = ctx.tile_dtypes[tile];
                    let bytes = multiply_u64(func, offset, dtype.size_bytes());
                    let addr = func.add_u64_register();
                    func.add_inst(Inst::add_u64(
                        addr.clone(),
                        ctx.shared_mem_ptrs[tile].clone(),
                        bytes,
                    ));
                    load_shared_as_f32(func, dtype, dest, addr);
                }
            }
        }
        Stmt::StoreScalar {
            target,
            index,
            value,
        } => {
            let offset = lower_expr(func, ctx, index);
            let value = ctx.get_or_alloc_reg(func, *value);
            match target {
                ScalarMemory::Global(param) => store_param_f32_at(func, ctx, param, offset, value),
                ScalarMemory::Shared(tile) => {
                    let dtype = ctx.tile_dtypes[tile];
                    let bytes = multiply_u64(func, offset, dtype.size_bytes());
                    let addr = func.add_u64_register();
                    func.add_inst(Inst::add_u64(
                        addr.clone(),
                        ctx.shared_mem_ptrs[tile].clone(),
                        bytes,
                    ));
                    store_shared_from_f32(func, dtype, addr, value);
                }
            }
        }
        Stmt::If { condition, body } => {
            let pred = predicate(func, ctx, condition);
            let yes = next_label(ctx, "scalar_if_body");
            let end = next_label(ctx, "scalar_if_end");
            func.add_inst(Inst::Bra {
                condition: pred,
                target: yes,
            });
            func.add_inst(Inst::BraUni { target: end });
            func.add_inst(Inst::Label(yes));
            lower_block(func, ctx, body);
            func.add_inst(Inst::Label(end));
        }
        Stmt::ForLoop {
            loop_var,
            start,
            end,
            carries,
            body,
        } => {
            for carry in carries {
                let initial = expression(func, ctx, &carry.initial);
                let dest = ctx.get_or_alloc_reg(func, carry.var);
                func.add_inst(Inst::mov_f32(dest, initial));
            }
            let counter = func.add_u64_register();
            let initial = lower_expr(func, ctx, start);
            // Bounds belong to the surrounding scope, even when a nested loop
            // shadows its parent's counter name.
            let limit = lower_expr(func, ctx, end);
            func.add_inst(Inst::mov_u64(counter.clone(), initial));
            let outer = ctx.index_vars.insert(loop_var.clone(), counter.clone());
            let begin = next_label(ctx, &format!("loop_start_{loop_var}"));
            let body_label = next_label(ctx, &format!("loop_body_{loop_var}"));
            let done = next_label(ctx, &format!("loop_end_{loop_var}"));
            func.add_inst(Inst::Label(begin));
            let finished = func.add_predicate_register();
            func.add_inst(Inst::setp_ge_u64(finished.clone(), counter.clone(), limit));
            func.add_inst(Inst::Bra {
                condition: finished,
                target: done,
            });
            func.add_inst(Inst::Label(body_label));
            lower_block(func, ctx, body);
            func.add_inst(Inst::add_u64(counter.clone(), counter, Operand::imm_u64(1)));
            func.add_inst(Inst::BraUni { target: begin });
            func.add_inst(Inst::Label(done));
            if let Some(value) = outer {
                ctx.index_vars.insert(loop_var.clone(), value);
            } else {
                ctx.index_vars.remove(loop_var);
            }
        }
        Stmt::WarpBroadcastLeader { dest, src } => {
            let src = ctx.get_or_alloc_reg(func, *src);
            let dest = ctx.get_or_alloc_reg(func, *dest);
            reduction::broadcast_leader(func, src, dest);
        }
        Stmt::WarpReduce {
            dest,
            src,
            op,
            broadcast,
        } => {
            let src = ctx.get_or_alloc_reg(func, *src);
            let dest = ctx.get_or_alloc_reg(func, *dest);
            func.add_inst(Inst::mov_f32(dest.clone(), src));
            let tree = if *broadcast {
                reduction::WarpTree::Butterfly
            } else {
                reduction::WarpTree::Leader
            };
            tree.emit(func, *op, &dest);
            if *op == ReduceOp::Mean {
                func.add_inst(Inst::div_f32(
                    dest.clone(),
                    dest.clone(),
                    Operand::imm_f32(32.0),
                ));
            }
        }
        _ => unreachable!("scalar dispatch only accepts scalar statements"),
    }
}

/// Compare the exact fractional part against both half thresholds. Adding
/// 0.5 before truncation would round the FP32 predecessor of 0.5 up to 1.
/// Selecting the unmodified integral part also preserves negative zero.
fn round_nearest_away<'a>(func: &mut Function<'a>, dst: Operand<'a, F32>, src: Operand<'a, F32>) {
    let whole = func.add_f32_register();
    let fraction = func.add_f32_register();
    func.add_inst(Inst::TruncF32 {
        dst: whole.clone(),
        src: src.clone(),
    });
    func.add_inst(Inst::sub_rn_f32(fraction.clone(), src, whole.clone()));
    let up = func.add_predicate_register();
    let down = func.add_predicate_register();
    func.add_inst(Inst::setp_ge_f32(
        up.clone(),
        fraction.clone(),
        Operand::imm_f32(0.5),
    ));
    func.add_inst(Inst::setp_ge_f32(
        down.clone(),
        Operand::imm_f32(-0.5),
        fraction,
    ));
    let greater = func.add_f32_register();
    let less = func.add_f32_register();
    func.add_inst(Inst::add_rn_f32(
        greater.clone(),
        whole.clone(),
        Operand::imm_f32(1.),
    ));
    func.add_inst(Inst::sub_rn_f32(
        less.clone(),
        whole.clone(),
        Operand::imm_f32(1.),
    ));
    func.add_inst(Inst::selp_f32(dst.clone(), greater, whole, up));
    func.add_inst(Inst::selp_f32(dst.clone(), less, dst, down));
}

pub(super) fn binary_stmt<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    dest: TileVar,
    a: TileVar,
    b: TileVar,
    op: BinaryOp,
) {
    let dest = ctx.get_or_alloc_reg(func, dest);
    let lhs = ctx.get_or_alloc_reg(func, a);
    let rhs = ctx.get_or_alloc_reg(func, b);
    func.add_inst(arithmetic(op, dest, lhs, rhs));
}

pub(super) fn arithmetic<'a>(
    op: BinaryOp,
    dest: Operand<'a, F32>,
    lhs: Operand<'a, F32>,
    rhs: Operand<'a, F32>,
) -> Inst<'a> {
    match op {
        BinaryOp::Add => Inst::add_f32(dest, lhs, rhs),
        BinaryOp::Sub => Inst::sub_f32(dest, lhs, rhs),
        BinaryOp::Mul => Inst::mul_f32(dest, lhs, rhs),
        BinaryOp::Div => Inst::div_f32(dest, lhs, rhs),
    }
}

pub(super) fn unary_stmt<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    dest: TileVar,
    src: TileVar,
    op: UnaryOp,
) {
    let dest = ctx.get_or_alloc_reg(func, dest);
    let value = ctx.get_or_alloc_reg(func, src);
    unary(func, op, Some(dest), value);
}

/// Statements and fused regions already own an output register. Inline
/// exponentials and logarithms allocate their intermediate before the result.
pub(super) fn unary<'a>(
    func: &mut Function<'a>,
    op: UnaryOp,
    dest: Option<Operand<'a, F32>>,
    value: Operand<'a, F32>,
) -> Operand<'a, F32> {
    let value = match op {
        UnaryOp::Exp => {
            let scaled = func.add_f32_register();
            func.add_inst(Inst::mul_f32(
                scaled.clone(),
                value,
                Operand::imm_f32(std::f32::consts::LOG2_E),
            ));
            scaled
        }
        UnaryOp::Log => {
            let log = func.add_f32_register();
            func.add_inst(Inst::lg2_f32(log.clone(), value));
            log
        }
        _ => value,
    };
    let out = dest.unwrap_or_else(|| func.add_f32_register());
    func.add_inst(match op {
        UnaryOp::Neg => Inst::neg_f32(out.clone(), value),
        UnaryOp::Relu => Inst::max_f32(out.clone(), value, Operand::imm_f32(0.0)),
        UnaryOp::Exp => Inst::ex2_f32(out.clone(), value),
        UnaryOp::Log => Inst::mul_f32(out.clone(), value, Operand::imm_f32(std::f32::consts::LN_2)),
    });
    out
}

fn expression<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    value: &ScalarExpr,
) -> Operand<'a, F32> {
    match value {
        ScalarExpr::Constant(value) => Operand::imm_f32(*value),
        ScalarExpr::Var(var) => ctx.get_or_alloc_reg(func, *var),
        ScalarExpr::Unary { op, value } => {
            let value = expression(func, ctx, value);
            let dest = func.add_f32_register();
            let output = matches!(op, UnaryOp::Neg | UnaryOp::Relu).then_some(dest);
            unary(func, *op, output, value)
        }
        ScalarExpr::Binary { op, lhs, rhs } => {
            let lhs = expression(func, ctx, lhs);
            let rhs = expression(func, ctx, rhs);
            let dest = func.add_f32_register();
            let inst = match op {
                ScalarBinaryOp::Arithmetic(op) => arithmetic(*op, dest.clone(), lhs, rhs),
                ScalarBinaryOp::DivRn => Inst::DivRnF32 {
                    dst: dest.clone(),
                    a: lhs,
                    b: rhs,
                },
                ScalarBinaryOp::Max => Inst::max_f32(dest.clone(), lhs, rhs),
                ScalarBinaryOp::AddRn => Inst::add_rn_f32(dest.clone(), lhs, rhs),
                ScalarBinaryOp::SubRn => Inst::sub_rn_f32(dest.clone(), lhs, rhs),
                ScalarBinaryOp::MulRn => Inst::mul_rn_f32(dest.clone(), lhs, rhs),
            };
            func.add_inst(inst);
            dest
        }
        ScalarExpr::Select {
            condition,
            then_value,
            else_value,
        } => {
            let condition = predicate(func, ctx, condition);
            let a = expression(func, ctx, then_value);
            let b = expression(func, ctx, else_value);
            let dest = func.add_f32_register();
            func.add_inst(Inst::selp_f32(dest.clone(), a, b, condition));
            dest
        }
    }
}
fn predicate<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    condition: &ScalarPredicate,
) -> Operand<'a, Pred> {
    let pred = func.add_predicate_register();
    match condition {
        ScalarPredicate::IndexLt { lhs, rhs } => {
            let lhs = lower_expr(func, ctx, lhs);
            let rhs = lower_expr(func, ctx, rhs);
            func.add_inst(Inst::setp_lt_u64(pred.clone(), lhs, rhs));
        }
        ScalarPredicate::Equal { lhs, rhs } => {
            let lhs = expression(func, ctx, lhs);
            let rhs = expression(func, ctx, rhs);
            func.add_inst(Inst::setp_eq_f32(pred.clone(), lhs, rhs));
        }
    }
    pred
}

#[cfg(test)]
mod rounding_tests;
#[cfg(test)]
mod warp_broadcast_leader_tests;

#[cfg(test)]
#[test]
fn packed_bit_loads_use_byte_offsets_and_f16_scales_use_element_offsets() -> anyhow::Result<()> {
    let mut builder = crate::tile::TileIRBuilder::new();
    builder.start_kernel("packed_fields");
    builder.add_param("packed", DType::U32, true);
    builder.add_param("scales", DType::F16, true);
    let mut ir = builder.finish();
    ir.body.stmts = vec![
        Stmt::LoadBits {
            dest: TileVar(0),
            source: "packed".into(),
            index: Expr::Const(3),
            shift: 5,
            bits: 3,
        },
        Stmt::LoadByte {
            dest: TileVar(1),
            source: "packed".into(),
            index: Expr::Const(2),
            signed: true,
        },
        Stmt::LoadScalar {
            dest: TileVar(2),
            source: ScalarMemory::Global("scales".into()),
            index: Expr::Const(3),
        },
    ];
    ir.validate_layouts()?;
    ir.optimize_indices()?;
    let arena = bumpalo::Bump::new();
    let mut module = Module::new_with_target((8, 9));
    module.add_function(tile_ir_to_function(ir, &arena, 0));
    let ptx = module.to_string();
    let has = |op: &str, suffix: &str| {
        ptx.lines()
            .any(|line| line.contains(op) && line.ends_with(suffix))
    };
    assert!(has("add.u64", ", 3;"));
    assert_eq!(ptx.matches("ld.global.u8").count(), 1);
    assert_eq!(ptx.matches("bfe.u32").count(), 1);
    assert!(has("bfe.u32", ", 5, 3;"));
    assert_eq!(ptx.matches("ld.global.s8").count(), 1);
    assert_eq!(ptx.matches("cvt.rn.f32.s32").count(), 2);
    assert!(has("mul.lo.u64", ", 3, 2;"));
    assert!(ptx.contains("ld.global.b16"));
    assert!(ptx.contains("cvt.f32.f16"));
    Ok(())
}
