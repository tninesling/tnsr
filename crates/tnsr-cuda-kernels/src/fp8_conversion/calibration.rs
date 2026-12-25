//! Hierarchical absolute maximum with one partial per full warp.
//! The last pass writes the dequantization scale directly.
use super::*;
use crate::tensor::{ReduceOp, UnaryOp};
use crate::tile::{Dim, LoopCarry, TileVar};

const WARP: usize = 32;
const CHUNK: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct CalibrationPass {
    pub input_len: usize,
    pub format: Fp8Format,
}

impl CalibrationPass {
    pub const BLOCK: (u32, u32, u32) = (32, 1, 1);

    pub fn output_len(self) -> usize {
        self.input_len.div_ceil(CHUNK)
    }

    pub fn ir(self) -> Result<TileIR> {
        self.ir_with_input(DType::F32)
    }

    /// The first pass may read BF16 storage directly. All partial maxima
    /// and the final scale are FP32 regardless of the input precision.
    pub fn ir_with_input(self, dtype: DType) -> Result<TileIR> {
        anyhow::ensure!(
            matches!(dtype, DType::F32 | DType::BF16),
            "invalid FP8 calibration storage"
        );
        let len = crate::extent(&[self.input_len])?;
        i32::try_from(self.output_len())?;
        let mut b = ScalarBuilder::default();
        let lane = Expr::ThreadIdx(Dim::X);
        let block = Expr::BlockIdx(Dim::X);
        let peak = b.var();
        let carries = vec![LoopCarry {
            var: peak,
            initial: E::Constant(0.),
        }];
        let name = b.loop_name("amax");
        b.fold(
            name,
            Expr::Const(i64::try_from(CHUNK / WARP)?),
            carries,
            |b, step| {
                let index = block.clone() * CHUNK + step * WARP + lane.clone();
                b.when(
                    ScalarPredicate::IndexLt {
                        lhs: index.clone(),
                        rhs: Expr::Const(i64::try_from(len)?),
                    },
                    |b| {
                        let x = b.load(ScalarMemory::Global("input".into()), index);
                        let abs = E::binary(Op::Max, x, E::unary(UnaryOp::Neg, x));
                        // max.f32 can drop a NaN. Carry +inf for any nonfinite sample
                        // until the final pass, which poisons the scale.
                        let finite = ScalarPredicate::Equal {
                            lhs: E::binary(Op::SubRn, x, x),
                            rhs: E::Constant(0.),
                        };
                        let sample = E::select(finite, abs, E::Constant(f32::INFINITY));
                        b.set(peak, E::binary(Op::Max, peak, sample));
                        Ok(())
                    },
                )
            },
        )?;
        let maximum = b.warp_all_reduce(peak, ReduceOp::Max);
        b.when(
            ScalarPredicate::IndexLt {
                lhs: lane,
                rhs: Expr::Const(1),
            },
            |b| {
                let value = if self.output_len() == 1 {
                    scale(b, maximum, self.format)?
                } else {
                    maximum
                };
                b.store(ScalarMemory::Global("output".into()), block, value);
                Ok(())
            },
        )?;
        Ok(TileIR {
            kernel_name: "fp8_amax".into(),
            params: vec![
                param("input", dtype, true),
                param("output", DType::F32, false),
            ],
            body: Block { stmts: b.stmts },
            shared_mem_bytes: 0,
        })
    }
}

fn scale(b: &mut ScalarBuilder, peak: TileVar, format: Fp8Format) -> Result<TileVar> {
    let upper = Fp8Config::calibrate(format, &[f32::MAX])?.scale();
    let raw = E::binary(Op::DivRn, peak, E::Constant(format.max_finite()));
    let positive = E::binary(Op::Max, raw, E::Constant(f32::from_bits(1)));
    let clamped = E::unary(
        UnaryOp::Neg,
        E::binary(
            Op::Max,
            E::unary(UnaryOp::Neg, positive),
            E::Constant(-upper),
        ),
    );
    let equal = |x| ScalarPredicate::Equal {
        lhs: E::Var(peak),
        rhs: E::Constant(x),
    };
    let finite = E::select(equal(0.), E::Constant(1.), clamped);
    Ok(b.value(E::select(
        equal(f32::INFINITY),
        E::Constant(f32::NAN),
        finite,
    )))
}
