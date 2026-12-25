//! FP8 [M,K] by [N,K] transposed, with one warp per 16x8 output tile.
//! Packed words contain four consecutive FP8 values, lowest column first.
use crate::tile::{
    Block, DType, Dim, Expr, KernelParam, LoopCarry, ScalarBinaryOp, ScalarBuilder, ScalarExpr,
    ScalarMemory, ScalarPredicate, Stmt, TileIR, TileVar,
};
use anyhow::{Result, ensure};
use tnsr_core::fp8::Fp8Format;

const M: usize = 16;
const N: usize = 8;
const K: usize = 32;
const PACK: usize = 4;

/// Reusable program key. Scales are runtime inputs so calibration can
/// change between launches without recompiling the matrix kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Linear {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub input: Fp8Format,
    pub weights: Fp8Format,
}

impl Linear {
    pub const BLOCK: (u32, u32, u32) = (32, 1, 1);

    pub fn grid(self) -> Result<(u32, u32, u32)> {
        crate::extent(&[self.m, self.k])?;
        crate::extent(&[self.n, self.k])?;
        crate::extent(&[self.m, self.n, size_of::<f32>()])?;
        ensure!(
            self.k.is_multiple_of(K),
            "FP8 linear requires K divisible by 32"
        );
        let x = i32::try_from(self.n.div_ceil(N))?;
        let y = u16::try_from(self.m.div_ceil(M))?;
        Ok((u32::try_from(x)?, u32::from(y), 1))
    }

    /// Bind [input words, weight words, input scale, weight scale, output].
    /// The scales each point to one FP32 dequantization multiplier.
    pub fn ir(self) -> Result<TileIR> {
        self.ir_with_output(DType::F32)
    }

    /// Apply the graph storage rounding once, after both FP32 scales.
    pub fn ir_with_output(self, dtype: DType) -> Result<TileIR> {
        ensure!(
            matches!(dtype, DType::F32 | DType::BF16),
            "invalid FP8 linear output"
        );
        self.grid()?;
        let mut b = ScalarBuilder::default();
        let lane = Expr::ThreadIdx(Dim::X);
        let group = Expr::ShiftRight(Box::new(lane.clone()), 2);
        let member = Expr::BitAnd(Box::new(lane), 3);
        let row = Expr::BlockIdx(Dim::Y) * M + group.clone();
        let col = Expr::BlockIdx(Dim::X) * N;
        let acc: [TileVar; 4] = std::array::from_fn(|_| b.var());
        let carries = acc
            .iter()
            .map(|&var| LoopCarry {
                var,
                initial: ScalarExpr::Constant(0.),
            })
            .collect();
        let steps = Expr::Const(i64::try_from(self.k / K)?);
        let name = b.loop_name("fp8_k");
        b.fold(name, steps, carries, |b, tile| {
            // PTX mma.m16n8k32 assigns four adjacent lanes to each group.
            // The first two A words cover rows 0..8 and 8..16 at K=0..16.
            // The other two repeat that order at K=16..32. B follows K.
            let base = tile * (K / PACK) + member.clone();
            let mut load = |source: &str, r: Expr, rows: usize, tile_size: usize, half: usize| {
                // Extra lanes on boundary tiles still participate in MMA.
                // Wrap only their loads and suppress their stores below.
                let r = if rows.is_multiple_of(tile_size) {
                    r
                } else {
                    Expr::Mod(Box::new(r), rows)
                };
                let index = r * (self.k / PACK) + base.clone() + Expr::Const(4) * half;
                let dest = b.var();
                b.stmts.push(Stmt::LoadPacked32 {
                    dest,
                    source: source.into(),
                    index,
                });
                dest
            };
            let a = std::array::from_fn(|i| {
                load(
                    "input",
                    row.clone() + Expr::Const(8) * (i % 2),
                    self.m,
                    M,
                    i / 2,
                )
            });
            let weights =
                std::array::from_fn(|i| load("weights", col.clone() + group.clone(), self.n, N, i));
            b.stmts.push(Stmt::Fp8Mma {
                dest: acc,
                a,
                b: weights,
                c: acc,
                a_e5m2: self.input == Fp8Format::E5M2,
                b_e5m2: self.weights == Fp8Format::E5M2,
            });
            Ok(())
        })?;
        let input_scale = b.load(ScalarMemory::Global("input_scale".into()), Expr::Const(0));
        let weight_scale = b.load(ScalarMemory::Global("weight_scale".into()), Expr::Const(0));
        for (i, value) in acc.into_iter().enumerate() {
            let r = row.clone() + Expr::Const(8) * (i / 2);
            let c = col.clone() + member.clone() * 2_usize + Expr::Const(1) * (i % 2);
            let scaled = ScalarExpr::binary(ScalarBinaryOp::MulRn, value, input_scale);
            let output = b.value(ScalarExpr::binary(
                ScalarBinaryOp::MulRn,
                scaled,
                weight_scale,
            ));
            guard(&mut b, r.clone(), self.m, M, |b| {
                guard(b, c.clone(), self.n, N, |b| {
                    b.store(
                        ScalarMemory::Global("output".into()),
                        r * self.n + c,
                        output,
                    );
                    Ok(())
                })
            })?;
        }
        let param = |name: &str, dtype, is_input| KernelParam {
            name: name.into(),
            dtype,
            is_input,
        };
        Ok(TileIR {
            kernel_name: "fp8_linear".into(),
            params: vec![
                param("input", DType::U32, true),
                param("weights", DType::U32, true),
                param("input_scale", DType::F32, true),
                param("weight_scale", DType::F32, true),
                param("output", dtype, false),
            ],
            body: Block { stmts: b.stmts },
            shared_mem_bytes: 0,
        })
    }
}

fn guard(
    b: &mut ScalarBuilder,
    index: Expr,
    size: usize,
    tile: usize,
    body: impl FnOnce(&mut ScalarBuilder) -> Result<()>,
) -> Result<()> {
    if size.is_multiple_of(tile) {
        body(b)
    } else {
        b.when(
            ScalarPredicate::IndexLt {
                lhs: index,
                rhs: Expr::Const(i64::try_from(size)?),
            },
            body,
        )
    }
}

#[cfg(test)]
mod tests;
