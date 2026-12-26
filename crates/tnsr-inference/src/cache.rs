//! Each logical layer owns one FP32 ring. Absolute positions drive RoPE;
//! the ring index is used only for keys and values.
use anyhow::{Context, Result};

pub(super) struct KvCache {
    pub(super) keys: Vec<f32>,
    pub(super) values: Vec<f32>,
    pub(super) limit: usize,
    pub(super) width: usize,
    pub(super) value_width: usize,
}

pub(super) fn rotate(x: &mut [f32], table: &[(f32, f32)]) {
    for head in x.chunks_exact_mut(2 * table.len()) {
        let (left, right) = head.split_at_mut(table.len());
        for ((a, b), &(sin, cos)) in left.iter_mut().zip(right).zip(table) {
            (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
        }
    }
}

impl KvCache {
    pub(super) fn new(width: usize, limit: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            limit,
            width,
            value_width: width,
        }
    }

    pub(super) fn reserve(&mut self, end: usize) -> Result<()> {
        let target = end.min(self.limit);
        // Clip geometric growth to the ring limit, including non-power-of-two windows.
        let slots = target
            .checked_next_power_of_two()
            .unwrap_or(target)
            .min(self.limit);
        let len = slots
            .checked_mul(self.width)
            .context("KV cache size overflow")?;
        self.keys.try_reserve_exact(len - self.keys.len())?;
        let values = slots
            .checked_mul(self.value_width)
            .context("value cache size overflow")?;
        self.values.try_reserve_exact(values - self.values.len())?;
        Ok(())
    }

    /// Return the offset in keys of the oldest entry, or the end on wrap.
    pub(super) fn push(&mut self, pos: usize, key: &[f32], value: &[f32]) -> usize {
        debug_assert_eq!((key.len(), value.len()), (self.width, self.value_width));
        let slot = (pos % self.limit) * self.width;
        if pos < self.limit {
            self.keys.extend_from_slice(key);
            self.values.extend_from_slice(value);
            return 0;
        }
        let end = slot + self.width;
        self.keys[slot..end].copy_from_slice(key);
        let v = (pos % self.limit) * self.value_width;
        self.values[v..v + self.value_width].copy_from_slice(value);
        end
    }

    pub(super) fn attention(
        &mut self,
        packed: &mut [f32],
        w: usize,
        heads: usize,
        rotations: &[(f32, f32)],
        start: usize,
    ) -> Vec<f32> {
        let d = w / heads;
        let stride = w + 2 * self.width;
        let group = w / self.width;
        let count = packed.len() / stride;
        let mut context = vec![0.; count * w];
        let mut scores = Vec::with_capacity((start + count).min(self.limit));
        for (i, row) in packed.chunks_exact_mut(stride).enumerate() {
            let (q, kv) = row.split_at_mut(w);
            let (k, v) = kv.split_at_mut(self.width);
            let offset = (start + i) * (d / 2);
            let table = &rotations[offset..offset + d / 2];
            rotate(q, table);
            rotate(k, table);
            let first = self.push(start + i, k, v);
            // Iterate chronologically even across wraparound to preserve FP32 order.
            let (old_keys, new_keys) = self.keys.split_at(first);
            let (old_values, new_values) = self.values.split_at(first);
            for (h, query) in q.chunks_exact(d).enumerate() {
                let kv_start = (h / group) * d;
                let range = kv_start..kv_start + d;
                scores.clear();
                for key in new_keys
                    .chunks_exact(self.width)
                    .chain(old_keys.chunks_exact(self.width))
                {
                    let dot: f32 = query
                        .iter()
                        .zip(&key[range.clone()])
                        .map(|(a, b)| a * b)
                        .sum();
                    scores.push(dot * (d as f32).sqrt().recip());
                }
                let total = softmax_sum(&mut scores);
                let out = &mut context[i * w + h * d..i * w + (h + 1) * d];
                let values = new_values
                    .chunks_exact(self.width)
                    .chain(old_values.chunks_exact(self.width));
                for (&p, value) in scores.iter().zip(values) {
                    let weight = p / total;
                    for (y, v) in out.iter_mut().zip(&value[range.clone()]) {
                        *y += weight * v;
                    }
                }
            }
        }
        context
    }
}

pub(super) fn softmax_sum(scores: &mut [f32]) -> f32 {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for x in scores.iter_mut() {
        *x = (*x - max).exp();
    }
    scores.iter().sum()
}
