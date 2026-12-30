use anyhow::{Context, Result, ensure};
const S: usize = 512;
pub const HEAD_WIDTH: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub batch: usize,
    pub heads: usize,
    pub sequence: usize,
    pub window: usize,
}
impl Shape {
    pub fn new(batch: usize, heads: usize) -> Result<Self> {
        let bh = batch
            .checked_mul(heads)
            .context("paired leaf BH overflow")?;
        ensure!(
            batch > 0 && heads > 0 && (64..=65535).contains(&bh),
            "paired leaf requires S512/D64 and 64<=BH<=65535"
        );
        Self::tiled(batch, heads, S)
    }

    /// Full 64-row tiles only. Bound all flat indices used by generated PTX.
    pub fn tiled(batch: usize, heads: usize, sequence: usize) -> Result<Self> {
        let shape = Self {
            batch,
            heads,
            sequence,
            window: sequence,
        };
        shape.validate()?;
        Ok(shape)
    }
    // The logical score count can reach 2^32 at B=1, H=16, S=16384.
    // Only the BF16 [B,H,S,D] tensors and smaller per-row statistics
    // are addressed in global memory. Score tiles stay in shared memory.
    pub fn validate(self) -> Result<()> {
        let bh = self
            .batch
            .checked_mul(self.heads)
            .context("attention BH overflow")?;
        ensure!(
            (1..=65535).contains(&bh)
                && (64..=16_384).contains(&self.sequence)
                && self.sequence.is_multiple_of(HEAD_WIDTH)
                && (1..=self.sequence).contains(&self.window)
                && bh
                    .checked_mul(self.sequence)
                    .and_then(|rows| rows.checked_mul(HEAD_WIDTH * size_of::<u16>()))
                    .is_some_and(|bytes| i32::try_from(bytes).is_ok()),
            "unsupported tiled attention shape {self:?}"
        );
        Ok(())
    }
    pub fn bh(self) -> usize {
        self.batch * self.heads
    }
    pub fn elements(self) -> usize {
        self.bh() * self.sequence * HEAD_WIDTH
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadLayout {
    HeadMajor,
    SequenceMajor,
}

/// A single choice for the COMPLETE pair, never independent per-operand modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Scalar,
    Async16,
}
impl Transport {
    pub fn kernel_name(self, scalar_name: String) -> String {
        match self {
            Self::Scalar => scalar_name,
            Self::Async16 => format!("{scalar_name}_Async16"),
        }
    }
}

#[test]
fn tiled_attention_bounds_physical_offsets_at_16k() -> Result<()> {
    for s in [12_288, 16_384] {
        let shape = Shape::tiled(1, 16, s)?;
        assert_eq!(shape.elements(), 16 * s * HEAD_WIDTH);
    }
    // At S=16K, 1024 batch-heads would require 2^31 bytes per BF16 operand.
    Shape::tiled(1, 1023, 16_384)?;
    assert!(Shape::tiled(1, 1024, 16_384).is_err());
    assert!(Shape::tiled(usize::MAX, 2, 16_384).is_err());
    assert!(Shape::tiled(1, 16, 16_383).is_err());
    assert!(Shape::tiled(1, 16, 16_384 + 64).is_err());
    Ok(())
}
