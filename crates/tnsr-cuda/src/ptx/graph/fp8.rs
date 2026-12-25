//! Preserve packed FP8 payloads as raw bits throughout fragment loads.
use super::*;

pub(super) fn lower<'a>(func: &mut Function<'a>, ctx: &mut LoweringContext<'a>, stmt: &Stmt) {
    match stmt {
        Stmt::LoadPacked32 {
            dest,
            source,
            index,
        } => {
            let word = lower_expr(func, ctx, index);
            let bytes = multiply_u64(func, word, size_of::<u32>());
            let addr = func.add_u64_register();
            func.add_inst(Inst::add_u64(
                addr.clone(),
                ctx.param_ptrs[source].clone(),
                bytes,
            ));
            let dst = func.add_b32_register();
            func.add_inst(Inst::LdGlobalB32 {
                dst: dst.clone(),
                addr,
            });
            ctx.packed_regs.insert(*dest, dst);
        }
        Stmt::Fp8Mma {
            dest,
            a,
            b,
            c,
            a_e5m2,
            b_e5m2,
        } => {
            let a = a.map(|var| ctx.packed_regs[&var].clone());
            let b = b.map(|var| ctx.packed_regs[&var].clone());
            let c = c.map(|var| ctx.get_or_alloc_reg(func, var));
            let dst = dest.map(|var| ctx.get_or_alloc_reg(func, var));
            func.mma_fp8(dst, a, b, c, *a_e5m2, *b_e5m2);
        }
        _ => unreachable!("expected an FP8 fragment operation"),
    }
}
