//! Paired online forward for full D64, Q64/K64 tiles.
//!
//! New numerical policy: F32 QK, BF16 unnormalized probabilities, explicit
//! RN numerator rescale and online m/l. Causal block pruning deliberately omits
//! future-key blocks (including their nonfinite propagation). Within a visited
//! block the additive mask is evaluated even for nonfinite scores. No zero,
//! empty-row or nonfinite shortcut is taken. This must only execute as part of
//! the separately qualified complete forward/backward pair.
pub use super::common::SHARED_BYTES;
use super::{QkvLayout, ReadLayout, Shape, Transport, common::*};
use crate::{
    tensor::{BinaryOp, ReduceOp},
    tile::*,
};
use anyhow::Result;

fn stats_index(query: Expr) -> Expr {
    statistics_index(SEQUENCE, query)
}
fn reduce(b: &mut ScalarBuilder, v: TileVar, op: ReduceOp) -> TileVar {
    let leader = b.warp_reduce(v, op);
    b.warp_broadcast_leader(leader)
}

/// Parameters: Q16,K16,V16,dense BHSD O16, interleaved F32 [BH,S,3].
/// Forward defines statistics slots0/1 only; the paired dQ kernel defines2.
/// All8 warps execute every CTA barrier; no conditional masked-memory shortcut.
pub fn ir(shape: Shape, layout: ReadLayout) -> Result<TileIR> {
    ir_with_transport(shape, layout, Transport::Scalar)
}

pub fn ir_with_transport(
    shape: Shape,
    layout: impl Into<QkvLayout>,
    transport: Transport,
) -> Result<TileIR> {
    let views = layout.into();
    views.validate(shape)?;
    let layout = views.query;
    let mut b = ScalarBuilder::default();
    let arena = arena(&mut b);
    let row = SharedLayout::row_major(TILE);
    let key = column(TILE);
    let q = view(&mut b, arena, 0, DType::BF16, row);
    let k = view(&mut b, arena, 8192, DType::BF16, key);
    let v = view(&mut b, arena, 8192, DType::BF16, row);
    let score = view(&mut b, arena, 16384, DType::F32, row);
    // Each P16 row occupies only the first128B of its F32 score row256B.
    let p = view(
        &mut b,
        arena,
        16384,
        DType::BF16,
        SharedLayout::row_major(128),
    );
    let numerator = view(&mut b, arena, 32768, DType::F32, row);
    let qs = schedule(row, key);
    let ps = schedule(SharedLayout::row_major(128), row);
    let qk = fragment(&mut b, qs);
    let pv = fragment(&mut b, ps);
    let query_base = Expr::BlockIdx(Dim::X) * TILE;
    if transport == Transport::Scalar {
        distribute(&mut b, "initialize", |b, i| {
            let query = query_base.clone() + div(i.clone(), TILE);
            let value = b.load(
                global("query"),
                input_index(shape, layout, query, rem(i.clone(), TILE)),
            );
            b.store(sm(q), i.clone(), value);
            let zero = b.value(ScalarExpr::Constant(0.));
            b.store(sm(numerator), i, zero);
            Ok(())
        })?;
    } else {
        stage_with_transport(
            &mut b,
            shape,
            layout,
            Stage {
                prefix: "initialize_query",
                group_size: 1,
                source: "query",
                row_base: query_base.clone(),
                dest: q,
                column_major: false,
            },
            transport,
        )?;
        distribute(&mut b, "initialize_numerator", |b, i| {
            let zero = b.value(ScalarExpr::Constant(0.));
            b.store(sm(numerator), i, zero);
            Ok(())
        })?;
    }
    let rows = b.loop_name("initialize_statistics");
    b.fold(rows, ix(TILE / 8), vec![], |b, r| {
        let row = r * 8usize + Expr::ThreadIdx(Dim::Y);
        b.when(
            ScalarPredicate::IndexLt {
                lhs: Expr::ThreadIdx(Dim::X),
                rhs: ix(1),
            },
            |b| {
                let index = statistics_index(shape.sequence, query_base.clone() + row);
                let neg = b.value(ScalarExpr::Constant(f32::NEG_INFINITY));
                let zero = b.value(ScalarExpr::Constant(0.));
                b.store(global("statistics"), index.clone(), neg);
                b.store(global("statistics"), index + ix(1), zero);
                Ok(())
            },
        )
    })?;
    finish_staging(&mut b, transport);
    b.barrier();
    let keys = b.loop_name("causal_keys");
    b.fold(keys, key_tiles(shape), vec![], |b, tile| {
        let key_base = key_base(shape, tile);
        stage_with_transport(
            b,
            shape,
            views.key,
            Stage {
                group_size: views.group_size,
                prefix: "stage_key",
                source: "key",
                row_base: key_base.clone(),
                dest: k,
                column_major: true,
            },
            transport,
        )?;
        finish_staging(b, transport);
        b.barrier();
        b.stmts.push(Stmt::Zero { tile: qk });
        mma(b, qk, q, k, qs);
        convert(b, score, qk);
        b.barrier(); // QK readers retire before K arena becomes V.
        let rows = b.loop_name("online_rows");
        b.fold(rows, ix(TILE / 8), vec![], |b, r| {
            let row = r * 8usize + Expr::ThreadIdx(Dim::Y);
            let query = query_base.clone() + row.clone();
            let lane = Expr::ThreadIdx(Dim::X);
            let mut scores = Vec::with_capacity(2);
            let maximum = b.value(ScalarExpr::Constant(f32::NEG_INFINITY));
            for group in 0..2 {
                let col = lane.clone() + ix(group * 32);
                let raw = b.load(sm(score), row.clone() * TILE + col.clone());
                let s = masked_score(b, raw, query.clone(), key_base.clone() + col, shape);
                b.set(maximum, ScalarExpr::binary(ScalarBinaryOp::Max, maximum, s));
                scores.push(s);
            }
            // Explicit WAR phase boundary: every warp loads both F32 score
            // halves before any lane may overwrite another lane's score bytes
            // through the padded P16 alias. Shuffle is not a memory fence.
            // All8 warps execute all8 row rounds and this unconditional join.
            b.barrier();
            let block_max = reduce(b, maximum, ReduceOp::Max);
            let old_m = b.value(ScalarExpr::Constant(0.));
            let old_l = b.value(ScalarExpr::Constant(0.));
            b.when(
                ScalarPredicate::IndexLt {
                    lhs: lane.clone(),
                    rhs: ix(1),
                },
                |b| {
                    let index = statistics_index(shape.sequence, query.clone());
                    let m = b.load(global("statistics"), index.clone());
                    let l = b.load(global("statistics"), index + ix(1));
                    b.set(old_m, m);
                    b.set(old_l, l);
                    Ok(())
                },
            )?;
            let old_m = b.warp_broadcast_leader(old_m);
            let old_l = b.warp_broadcast_leader(old_l);
            let next = b.value(ScalarExpr::binary(ScalarBinaryOp::Max, old_m, block_max));
            let alpha = exp_difference(b, old_m, next);
            let sum = b.value(ScalarExpr::Constant(0.));
            for (group, s) in scores.into_iter().enumerate() {
                let weight = exp_difference(b, s, next);
                b.set(sum, ScalarExpr::binary(ScalarBinaryOp::AddRn, sum, weight));
                b.store(
                    sm(p),
                    row.clone() * 128usize + lane.clone() + ix(group * 32),
                    weight,
                );
                let col = lane.clone() + ix(group * 32);
                let old = b.load(sm(numerator), row.clone() * TILE + col.clone());
                let rescaled = rn(b, ScalarBinaryOp::MulRn, alpha, old);
                b.store(sm(numerator), row.clone() * TILE + col, rescaled);
            }
            let block_sum = reduce(b, sum, ReduceOp::Sum);
            let scaled_l = rn(b, ScalarBinaryOp::MulRn, alpha, old_l);
            let next_l = rn(b, ScalarBinaryOp::AddRn, scaled_l, block_sum);
            b.when(
                ScalarPredicate::IndexLt {
                    lhs: lane,
                    rhs: ix(1),
                },
                |b| {
                    let index = statistics_index(shape.sequence, query);
                    b.store(global("statistics"), index.clone(), next);
                    b.store(global("statistics"), index + ix(1), next_l);
                    Ok(())
                },
            )?;
            Ok(())
        })?;
        stage_with_transport(
            b,
            shape,
            views.value,
            Stage {
                group_size: views.group_size,
                prefix: "stage_value",
                source: "value",
                row_base: key_base.clone(),
                dest: v,
                column_major: false,
            },
            transport,
        )?;
        finish_staging(b, transport);
        b.barrier(); // publishes P, V and rescaled numerator to all MMA warps.
        convert(b, pv, numerator);
        mma(b, pv, p, v, ps);
        convert(b, numerator, pv);
        b.barrier(); // numerator and V readers retire before next block.
        Ok(())
    })?;
    distribute(&mut b, "store_output", |b, i| {
        let query = query_base.clone() + div(i.clone(), TILE);
        let num = b.load(sm(numerator), i.clone());
        let den = b.load(
            global("statistics"),
            statistics_index(shape.sequence, query.clone()) + ix(1),
        );
        let output = b.value(ScalarExpr::binary(
            ScalarBinaryOp::Arithmetic(BinaryOp::Div),
            num,
            den,
        ));
        b.store(
            global("output_0"),
            (Expr::BlockIdx(Dim::Y) * shape.sequence + query) * TILE + rem(i, TILE),
            output,
        );
        Ok(())
    })?;
    Ok(TileIR {
        kernel_name: views.specialize(transport.kernel_name(format!(
            "training_attention_online_forward_q64_k64_{}",
            match layout {
                ReadLayout::HeadMajor => "bhsd",
                ReadLayout::SequenceMajor => "bshd",
            }
        ))),
        params: vec![
            param("query", DType::BF16, true),
            param("key", DType::BF16, true),
            param("value", DType::BF16, true),
            param("output_0", DType::BF16, false),
            param("statistics", DType::F32, false),
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: SHARED_BYTES,
    })
}

#[cfg(test)]
mod tests;

/// Experimental statistics storage. Global delegates to the unchanged accepted
/// generator; Registers is available to the opt-in, resource-qualified pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatisticsStorage {
    Global,
    Registers,
}
pub fn ir_with_statistics(
    shape: Shape,
    layout: ReadLayout,
    transport: Transport,
    statistics: StatisticsStorage,
) -> Result<TileIR> {
    let global = ir_with_transport(shape, layout, transport)?;
    match statistics {
        StatisticsStorage::Global => Ok(global),
        StatisticsStorage::Registers => register_stats::transform(global),
    }
}
mod register_stats;
