//! One warp per 256 weights. Keep updated FP32 moments live until the new
//! scales are known. All stores are unpublished until the owner checks health.
use super::*;
use anyhow::ensure;

fn global(name: &str) -> ScalarMemory {
    ScalarMemory::Global(name.into())
}

fn load_code(
    b: &mut ScalarBuilder,
    name: &str,
    index: &Expr,
    signed: bool,
    scale: TileVar,
) -> TileVar {
    let dest = b.var();
    b.stmts.push(Stmt::LoadByte {
        source: name.into(),
        index: index.clone(),
        signed,
        dest,
    });
    b.value(E::binary(Op::MulRn, dest, scale))
}

// The caller also rejects nonfinite moment values. Check the scale separately
// so a nonzero peak cannot silently underflow to an all-zero block, and future
// decoding of the maximum code cannot overflow.
fn write_block(
    b: &mut ScalarBuilder,
    len: i64,
    values: Vec<TileVar>,
    signed: bool,
) -> Result<TileVar> {
    let (codes, scales, limit) = if signed {
        ("next_m_codes", "next_m_scales", 127.)
    } else {
        ("next_v_codes", "next_v_scales", 255.)
    };
    let peak = b.value(E::Constant(0.));
    for &x in &values {
        b.set(
            peak,
            max(peak, if signed { max(x, neg(x)) } else { x.into() }),
        );
    }
    let peak = b.warp_all_reduce(peak, ReduceOp::Max);
    let scale = b.value(E::binary(Op::DivRn, peak, E::Constant(limit)));
    let denom = b.value(E::select(zero(scale), E::Constant(1.), scale));
    let high = b.value(E::binary(Op::MulRn, scale, E::Constant(limit)));
    let error = b.value(E::select(
        zero(scale),
        E::select(zero(peak), E::Constant(0.), E::Constant(1.)),
        E::binary(Op::SubRn, high, high),
    ));
    b.when(inside(Expr::ThreadIdx(Dim::X), 1), |b| {
        b.store(global(scales), Expr::BlockIdx(Dim::X), scale);
        Ok(())
    })?;
    store_codes(b, len, signed, values, denom, codes)?;
    Ok(error)
}

/// AdamW with the ten settings from AdamUpdate. Uses explicit FP32 RN
/// arithmetic throughout. Inputs and outputs must be disjoint, with zeroed
/// padding bytes. Output health is one FP32 value per block, zero on success.
pub fn fused_adamw(len: usize) -> Result<TileIR> {
    ensure!(
        u32::try_from(len).is_ok(),
        "packed AdamW length exceeds CUDA index range"
    );
    let len = i64::try_from(crate::extent(&[len])?)?;
    let mut b = ScalarBuilder::default();
    let [lr, b1, b2, a1, a2, c1, c2, eps, decay, clip] =
        std::array::from_fn(|i| b.load(global("settings"), Expr::Const(i as i64)));
    let sm = b.load(global("m_scales"), Expr::BlockIdx(Dim::X));
    let sv = b.load(global("v_scales"), Expr::BlockIdx(Dim::X));
    let bad = b.value(E::Constant(0.));
    let mut moments = Vec::new();
    let mut variances = Vec::new();
    let mul = |a: TileVar, b: TileVar| E::binary(Op::MulRn, a, b);
    for i in 0..BLOCK / THREADS {
        let index = offset(i);
        // Inactive lanes contribute zero to the full-warp reductions.
        let m = b.value(E::Constant(0.));
        let v = b.value(E::Constant(0.));
        b.when(inside(index.clone(), len), |b| {
            let w = b.load(global("weight"), index.clone());
            let grad = b.load(global("gradient"), index.clone());
            let g = b.value(mul(grad, clip));
            let old_m = load_code(b, "m_codes", &index, true, sm);
            let old_v = load_code(b, "v_codes", &index, false, sv);
            b.set(m, E::binary(Op::AddRn, mul(old_m, b1), mul(g, a1)));
            b.set(
                v,
                E::binary(
                    Op::AddRn,
                    mul(old_v, b2),
                    E::binary(Op::MulRn, mul(g, a2), g),
                ),
            );
            let adjusted = b.value(E::binary(Op::DivRn, v, c2));
            let root = b.sqrt(adjusted);
            let delta = E::binary(
                Op::DivRn,
                E::binary(Op::MulRn, lr, E::binary(Op::DivRn, m, c1)),
                E::binary(Op::AddRn, root, eps),
            );
            let base = E::binary(Op::SubRn, w, E::binary(Op::MulRn, mul(w, decay), lr));
            let next = b.value(E::binary(Op::SubRn, base, delta));
            b.store(global("next_weight"), index, next);
            // x-x poisons health for NaN or infinity. A negative variance
            // also contributes a positive error. No cancellation is possible.
            for x in [next, m, v] {
                let check = if x == v {
                    max(x, E::Constant(0.))
                } else {
                    x.into()
                };
                b.set(
                    bad,
                    E::binary(Op::AddRn, bad, E::binary(Op::SubRn, check, x)),
                );
            }
            Ok(())
        })?;
        moments.push(m);
        variances.push(v);
    }
    let bad = b.warp_reduce(bad, ReduceOp::Sum);
    let m_bad = write_block(&mut b, len, moments, true)?;
    let v_bad = write_block(&mut b, len, variances, false)?;
    b.when(inside(Expr::ThreadIdx(Dim::X), 1), |b| {
        let health = b.value(E::binary(
            Op::AddRn,
            bad,
            E::binary(Op::AddRn, m_bad, v_bad),
        ));
        b.store(global("health"), Expr::BlockIdx(Dim::X), health);
        Ok(())
    })?;
    Ok(TileIR {
        kernel_name: "fused_packed_adamw".into(),
        params: vec![
            param("weight", DType::F32, true),
            param("gradient", DType::F32, true),
            param("m_codes", DType::U32, true),
            param("m_scales", DType::F32, true),
            param("v_codes", DType::U32, true),
            param("v_scales", DType::F32, true),
            param("settings", DType::F32, true),
            param("next_weight", DType::F32, false),
            param("next_m_codes", DType::U32, false),
            param("next_m_scales", DType::F32, false),
            param("next_v_codes", DType::U32, false),
            param("next_v_scales", DType::F32, false),
            param("health", DType::F32, false),
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    })
}

#[test]
fn packed_adamw_abi_and_extents() -> Result<()> {
    for len in [1, 31, 32, 255, 256, 257, 768 * 2048] {
        let mut ir = fused_adamw(len)?;
        ir.validate_layouts()?;
        assert_eq!(ir.params.len(), 13);
        assert_eq!(ir.shared_mem_bytes, 0);
        ir.params[10].is_input = true;
        assert!(ir.validate_layouts().is_err());
    }
    assert!(fused_adamw(0).is_err());
    assert!(fused_adamw(usize::MAX).is_err());
    Ok(())
}

#[cfg(test)]
mod tests;
