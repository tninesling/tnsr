//! Scalar references for GGML's packed layouts. The code order is not linear
//! within a block. Keep scales in FP32 arithmetic after unpacking FP16.
//! See <https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c>.
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use tnsr_core::quantization::{WeightFormat, quantize_block};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Encoding {
    F32,
    F16,
    Bf16,
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Q4_0,
}

impl Encoding {
    pub(super) fn from_code(code: u32, name: &str) -> Result<Self> {
        Ok(match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::Bf16,
            _ => bail!("{name}: unsupported GGML tensor type {code}"),
        })
    }

    /// Logical scalar count and byte count per block.
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q4_0 => (32, 18),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }

    pub fn row_bytes(self, width: usize) -> Result<usize> {
        let (elements, bytes) = self.block();
        ensure!(
            width > 0 && width.is_multiple_of(elements),
            "width {width} incompatible with {self:?}"
        );
        (width / elements)
            .checked_mul(bytes)
            .context("GGUF row overflow")
    }

    pub fn decode(self, bytes: &[u8]) -> Result<Vec<f32>> {
        let (elements, size) = self.block();
        ensure!(
            !bytes.is_empty() && bytes.len().is_multiple_of(size),
            "incomplete {self:?} block"
        );
        let n = (bytes.len() / size)
            .checked_mul(elements)
            .context("GGUF element count overflow")?;
        let mut out = Vec::new();
        out.try_reserve_exact(n)?;
        for block in bytes.chunks_exact(size) {
            match self {
                Self::F32 => out.push(f32::from_le_bytes(block.try_into()?)),
                Self::F16 => out.push(f16::from_le_bytes(block.try_into()?).to_f32()),
                Self::Bf16 => out.push(bf16::from_le_bytes(block.try_into()?).to_f32()),
                Self::Q8_0 => {
                    let scale = fp16(block, 0);
                    out.extend(block[2..].iter().map(|&v| scale * signed(v)));
                }
                Self::Q4_0 => {
                    let scale = fp16(block, 0);
                    for shift in [0, 4] {
                        out.extend(
                            block[2..]
                                .iter()
                                .map(|&v| scale * (f32::from((v >> shift) & 15) - 8.)),
                        );
                    }
                }
                Self::Q4K | Self::Q5K => affine(block, &mut out),
                Self::Q6K => symmetric(block, &mut out),
            }
        }
        ensure!(out.iter().all(|v| v.is_finite()), "nonfinite {self:?} data");
        Ok(out)
    }
}

fn fp16(block: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([block[i], block[i + 1]]).to_f32()
}

fn signed(v: u8) -> f32 {
    f32::from(i8::from_le_bytes([v]))
}

// Eight groups of 32 have separate six-bit scales and minimums. The high
// two bits for groups 4..8 live in the first eight scale/minimum bytes.
fn affine(block: &[u8], out: &mut Vec<f32>) {
    let scale = fp16(block, 0);
    let minimum = fp16(block, 2);
    let packed = &block[4..16];
    let (high, low) = block[16..].split_at(block.len() - 144);
    for g in 0..8 {
        let (s, m) = if g < 4 {
            (packed[g] & 63, packed[g + 4] & 63)
        } else {
            let pair = packed[g + 4];
            (
                (pair & 15) | ((packed[g - 4] >> 6) << 4),
                (pair >> 4) | ((packed[g] >> 6) << 4),
            )
        };
        let codes = &low[(g / 2) * 32..][..32];
        let shift = 4 * (g % 2);
        let factor = scale * f32::from(s);
        let bias = minimum * f32::from(m);
        // Fill one complete scale group so the compiler can vectorize across
        // lanes without a capacity check or a Q4/Q5 branch per element.
        let mut group = [0.; 32];
        if high.is_empty() {
            for i in 0..32 {
                group[i] = factor * f32::from((codes[i] >> shift) & 15) - bias;
            }
        } else {
            for i in 0..32 {
                let extra = ((high[i] >> g) & 1) << 4;
                group[i] = factor * f32::from(((codes[i] >> shift) & 15) | extra) - bias;
            }
        }
        out.extend_from_slice(&group);
    }
}

// Q6_K interleaves four groups per 128 elements. Signed scales change
// every 16 elements. Six-bit coefficients are biased by 32.
fn symmetric(block: &[u8], out: &mut Vec<f32>) {
    let scale = fp16(block, 208);
    for g in 0..8 {
        let half = g / 4;
        let lo = &block[half * 64 + g % 2 * 32..][..32];
        let hi = &block[128 + half * 32..][..32];
        let mut group = [0.; 32];
        for sub in 0..2 {
            let factor = scale * signed(block[192 + g * 2 + sub]);
            for lane in sub * 16..sub * 16 + 16 {
                let low = (lo[lane] >> (4 * (g % 4 / 2))) & 15;
                let high = (hi[lane] >> (2 * (g % 4))) & 3;
                group[lane] = factor * (f32::from(low | (high << 4)) - 32.);
            }
        }
        out.extend_from_slice(&group);
    }
}

pub(super) fn write_packed(output: &mut Vec<u8>, bytes: &[u8], format: WeightFormat) -> Result<()> {
    let (words, tail) = bytes.as_chunks::<4>();
    let (blocks, rest) = words.as_chunks::<32>();
    ensure!(
        tail.is_empty() && rest.is_empty(),
        "incomplete {format:?} input block"
    );
    for block in blocks {
        let (scale, codes) = quantize_block(&block.map(f32::from_le_bytes), format)?;
        output.extend(scale.to_le_bytes());
        match format {
            WeightFormat::Q8_0 => output.extend(codes.map(i8::cast_unsigned)),
            WeightFormat::Q4_0 => {
                // GGML biases signed [-8, 7] codes and pairs columns 16 apart.
                let biased = codes.map(|code| (code + 8).cast_unsigned());
                for i in 0..16 {
                    output.push(biased[i] | (biased[i + 16] << 4));
                }
            }
            WeightFormat::F32 => bail!("expected a packed GGUF format"),
        }
    }
    Ok(())
}
