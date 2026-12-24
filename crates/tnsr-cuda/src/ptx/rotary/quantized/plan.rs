use super::*;

/// A contiguous matrix. Rows contain only complete 256-scalar blocks.
#[derive(Clone, Copy)]
pub struct PackedMatrix<'a> {
    pub format: PackedFormat,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
}

pub struct LayerWeights<'a> {
    pub attention_norm: Vec<f32>,
    pub qkv: [PackedMatrix<'a>; 3],
    pub biases: [Vec<f32>; 3],
    pub attention_out: PackedMatrix<'a>,
    pub ffn_norm: Vec<f32>,
    pub gate_up: [PackedMatrix<'a>; 2],
    pub down: PackedMatrix<'a>,
}

pub struct Weights<'a> {
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub capacity: usize,
    pub epsilon: f32,
    pub layers: Vec<LayerWeights<'a>>,
    pub embedding: PackedMatrix<'a>,
    pub final_norm: Vec<f32>,
    pub output: PackedMatrix<'a>,
}

/// Exact allocation payloads, excluding driver/module overhead and allocator
/// rounding. The caller chooses headroom for these and other processes.
#[derive(Debug, Default, PartialEq)]
pub struct MemoryPlan {
    pub weights: usize,
    pub kv: usize,
    pub workspace: usize,
}

impl MemoryPlan {
    pub fn required(&self, reserve: usize) -> Result<usize> {
        [self.weights, self.kv, self.workspace, reserve]
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .context("CUDA budget overflow")
    }

    pub fn check(&self, free: usize, reserve: usize) -> Result<()> {
        let need = self.required(reserve)?;
        ensure!(
            need <= free,
            "insufficient CUDA memory: short by {} bytes ({free} free, {} weights, {} KV, {} workspace, {reserve} reserve)",
            need - free,
            self.weights,
            self.kv,
            self.workspace
        );
        Ok(())
    }

    fn vector(&mut self, values: &[f32], len: usize) -> Result<()> {
        ensure!(
            values.len() == len && values.iter().all(|x| x.is_finite()),
            "invalid FP32 vector, expected {len} values"
        );
        self.weights = self
            .weights
            .checked_add(std::mem::size_of_val(values))
            .context("vector size overflow")?;
        Ok(())
    }

    fn matrix(&mut self, m: PackedMatrix<'_>, rows: usize, cols: usize) -> Result<()> {
        let size = m.format.bytes();
        let bytes = rows
            .checked_mul(cols / 256)
            .and_then(|n| n.checked_mul(size))
            .context("packed size overflow")?;
        ensure!(
            m.rows == rows && m.cols == cols && cols.is_multiple_of(256) && m.data.len() == bytes,
            "expected {rows}x{cols} {:?} ({bytes} bytes), got {}x{} ({} bytes)",
            m.format,
            m.rows,
            m.cols,
            m.data.len()
        );
        // Every byte pattern is valid for codes. A half scale with an all-ones
        // exponent is nonfinite and must fail before any device work.
        let valid = m.data.chunks_exact(size).all(|b| match m.format {
            PackedFormat::Q4K => b[1] & 0x7c != 0x7c && b[3] & 0x7c != 0x7c,
            PackedFormat::Q6K => b[209] & 0x7c != 0x7c,
        });
        ensure!(valid, "nonfinite {:?} scale", m.format);
        self.weights = self
            .weights
            .checked_add(bytes)
            .context("model size overflow")?;
        Ok(())
    }
}

impl Weights<'_> {
    pub(super) fn shape(&self) -> RotaryStep {
        RotaryStep {
            width: self.width,
            heads: self.heads,
            kv_heads: self.kv_heads,
            batch: 1,
            capacity: self.capacity,
        }
    }

    pub fn plan(&self) -> Result<MemoryPlan> {
        self.shape().validate()?;
        let (w, h) = (self.width, self.hidden);
        ensure!(
            w <= 8192
                && w.is_multiple_of(256)
                && (1..=65536).contains(&h)
                && h.is_multiple_of(256)
                && (1..=1_048_576).contains(&self.vocab)
                && (1..=1024).contains(&self.layers.len())
                && u32::try_from(self.capacity).is_ok()
                && self.epsilon.is_finite()
                && self.epsilon > 0.,
            "invalid packed rotary dimensions or epsilon"
        );
        let d = w / self.heads;
        let kv = d * self.kv_heads;
        let mut plan = MemoryPlan::default();
        plan.matrix(self.embedding, self.vocab, w)
            .context("token embedding")?;
        plan.matrix(self.output, self.vocab, w)
            .context("output head")?;
        plan.vector(&self.final_norm, w).context("final norm")?;
        for (i, l) in self.layers.iter().enumerate() {
            let check = |plan: &mut MemoryPlan| -> Result<()> {
                plan.vector(&l.attention_norm, w)?;
                plan.vector(&l.ffn_norm, w)?;
                for (j, rows) in [w, kv, kv].into_iter().enumerate() {
                    plan.matrix(l.qkv[j], rows, w)
                        .with_context(|| format!("QKV projection {j}"))?;
                    plan.vector(&l.biases[j], rows)
                        .with_context(|| format!("QKV bias {j}"))?;
                }
                plan.matrix(l.attention_out, w, w)
                    .context("attention output")?;
                for m in l.gate_up {
                    plan.matrix(m, h, w).context("gate/up")?;
                }
                plan.matrix(l.down, w, h).context("down")?;
                Ok(())
            };
            check(&mut plan).with_context(|| format!("layer {i}"))?;
        }
        plan.kv = [2, self.layers.len(), self.capacity, kv, 4]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .context("KV size overflow")?;
        let n = CHUNK.min(self.capacity);
        // x, residual, norm, query, attention, QKV, gate/up, gate. Also
        // account for interleaved sin/cos, the metadata and one logits row.
        let scratch = n * (6 * w + 2 * kv + 3 * h) + self.vocab + 1 + 2 * n;
        plan.workspace = self
            .capacity
            .checked_mul(d)
            .and_then(|a| a.checked_add(scratch))
            .and_then(|a| a.checked_mul(4))
            .context("workspace size overflow")?;
        plan.required(0)?;
        Ok(plan)
    }
}
