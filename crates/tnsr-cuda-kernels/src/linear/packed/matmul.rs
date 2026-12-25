//! Weight-only GEMM. A full CTA stages a 32x256 activation slab and
//! 32 packed rows in BF16. One warp owns each 16x16 output fragment.
//! All warps reach both barriers, including on the last K block.
use super::{Format, blocks, global, kernel, lane, unpack};
use crate::mma::{bf16_schedule, fragment, mma, shared, shared_layout, to_shared};
use crate::tensor::BinaryOp::Add;
use crate::tile::{DType, Dim, Expr, ScalarBuilder, ScalarMemory, SharedLayout, Stmt, TileIR};
use crate::{extent, index, math};
use anyhow::{Result, ensure};

const TILE: usize = 32;
const K: usize = 256;
const WARPS: usize = 4;

/// X * W^T with FP32 input, optional bias and residual, and FP32
/// output. Weights are row-major GGML K blocks.
/// Each output slice occupies [offset, offset + rows) in a row of stride
/// elements. Bias is local to the slice, residual uses the output layout.
#[derive(Clone, Copy, Debug, PartialOrd, Ord, PartialEq, Eq)]
pub struct Linear {
    pub format: Format,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub offset: usize,
    pub bias: bool,
    pub residual: bool,
}

impl Linear {
    pub const BF16_TILE: usize = TILE;
    pub const BF16_BLOCK: (u32, u32, u32) = (32, 4, 1);

    /// Only complete tiles are supported. Smaller shapes and tail rows
    /// must use a separate kernel. X and W share the same K dimension.
    pub fn bf16_grid(&self, tokens: usize) -> Result<(u32, u32, u32)> {
        let count = blocks(self.cols)?;
        ensure!(
            self.rows.is_multiple_of(TILE)
                && tokens.is_multiple_of(TILE)
                && self
                    .offset
                    .checked_add(self.rows)
                    .is_some_and(|end| end <= self.stride),
            "packed BF16 matmul needs complete tiles and a valid output slice"
        );
        extent(&[self.rows, count, self.format.bytes()])?;
        extent(&[tokens, self.cols, 4])?;
        extent(&[tokens, self.stride, 4])?;
        let x = i32::try_from(self.rows / TILE)?;
        let y = u16::try_from(tokens / TILE)?;
        Ok((u32::try_from(x)?, u32::from(y), 1))
    }

    /// Decode and round both operands to BF16 in shared memory. Accumulate
    /// and add in FP32. Launch with bf16_grid(tokens) and BF16_BLOCK.
    /// Bind the same packed allocation twice for byte codes and FP16
    /// scales, followed by X, optional bias, optional residual, and output.
    pub fn bf16_ir(&self) -> Result<TileIR> {
        self.bf16_grid(TILE)?;
        let count = self.cols / K;
        let mut schedule = bf16_schedule(TILE, TILE, K, WARPS);
        // Logical B is [K, N]. Consecutive elements of a weight row
        // remain contiguous, so each warp can write a full group at once.
        schedule.operand_layouts.1 = SharedLayout {
            row_stride: K,
            column_major: true,
            xor_mask: 0,
        };
        let mut b = ScalarBuilder::default();
        let x = shared(&mut b, TILE, K, DType::BF16);
        let w = shared_layout(&mut b, K, TILE, DType::BF16, schedule.operand_layouts.1);
        let accum = fragment(&mut b, schedule);
        let out = shared(&mut b, TILE, TILE, DType::F32);
        let first_token = Expr::BlockIdx(Dim::Y) * TILE;
        let first_weight = Expr::BlockIdx(Dim::X) * TILE;
        let local_row = |turn: Expr| turn * WARPS + Expr::ThreadIdx(Dim::Y);
        b.stmts.push(Stmt::Zero { tile: accum });
        b.fold("chunk".into(), index(count), vec![], |b, chunk| {
            b.fold("stage".into(), index(TILE / WARPS), vec![], |b, turn| {
                let row = local_row(turn);
                let packed_block = (first_weight.clone() + row.clone()) * count + chunk.clone();
                let input = (first_token.clone() + row.clone()) * self.cols + chunk * K;
                unpack(b, self.format, packed_block, |b, col, weight| {
                    let addr = row.clone() * K + col.clone();
                    let activation = b.load(global("input"), input.clone() + col);
                    b.store(ScalarMemory::Shared(x), addr.clone(), activation);
                    b.store(ScalarMemory::Shared(w), addr, weight);
                });
                Ok(())
            })?;
            b.barrier();
            mma(b, accum, x, w, schedule);
            b.barrier();
            Ok(())
        })?;
        to_shared(&mut b, out, accum);
        let mut inputs = vec!["input"];
        let col = first_weight + lane();
        let bias = self.bias.then(|| {
            inputs.push("bias");
            b.load(global("bias"), col.clone())
        });
        if self.residual {
            inputs.push("residual");
        }
        b.fold("write".into(), index(TILE / WARPS), vec![], |b, turn| {
            let row = local_row(turn);
            let dest = (first_token + row.clone()) * self.stride + index(self.offset) + col;
            let mut value = b.load(ScalarMemory::Shared(out), row * TILE + lane());
            if let Some(bias) = bias {
                value = b.value(math(Add, value, bias));
            }
            if self.residual {
                let residual = b.load(global("residual"), dest.clone());
                value = b.value(math(Add, value, residual));
            }
            b.store(global("output"), dest, value);
            Ok(())
        })?;
        let mut ir = kernel("packed_bf16_matmul", &inputs, b);
        ir.shared_mem_bytes = schedule.shared_mem_bytes();
        Ok(ir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_bf16_tiles_and_launch_bounds() -> Result<()> {
        let spec = Linear {
            format: Format::Q4K,
            rows: 64,
            cols: 512,
            stride: 80,
            offset: 8,
            bias: true,
            residual: true,
        };
        assert_eq!(spec.bf16_grid(96)?, (2, 3, 1));
        for n in [0, 1, 31, 33, 65536 * TILE, usize::MAX] {
            assert!(spec.bf16_grid(n).is_err());
        }
        for bad in [
            Linear { rows: 0, ..spec },
            Linear { rows: 33, ..spec },
            Linear { cols: 0, ..spec },
            Linear { cols: 128, ..spec },
            Linear { stride: 71, ..spec },
            Linear {
                offset: usize::MAX,
                ..spec
            },
        ] {
            assert!(bad.bf16_ir().is_err());
        }
        for format in [Format::Q4K, Format::Q6K] {
            let mut ir = Linear { format, ..spec }.bf16_ir()?;
            assert_eq!(ir.shared_mem_bytes, 36 * 1024);
            ir.validate_layouts()?;
            ir.optimize_indices()?;
            ir.validate_layouts()?;
        }
        Ok(())
    }
}
