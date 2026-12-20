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
    pub fn validate(self) -> Result<()> {
        let bh = self
            .batch
            .checked_mul(self.heads)
            .context("attention BH overflow")?;
        ensure!(
            (1..=65535).contains(&bh)
                && (64..=8192).contains(&self.sequence)
                && self.sequence.is_multiple_of(HEAD_WIDTH)
                && (1..=self.sequence).contains(&self.window)
                && bh
                    .checked_mul(self.sequence)
                    .and_then(|rows| rows.checked_mul(HEAD_WIDTH * 2))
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
