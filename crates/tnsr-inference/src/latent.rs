//! CPU multi-head latent attention. Cache one shared positional key and
//! one normalized latent per token, independent of the number of heads.
use super::{
    KvCache, RotaryDecoderConfig,
    cache::{rotate, softmax_sum},
    norm,
};

pub(super) struct Latent {
    pub norm: Vec<f32>,
    /// Content-key rows for all heads, then value rows for all heads.
    pub up: Vec<f32>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add_scaled(out: &mut [f32], x: &[f32], scale: f32) {
    for (a, b) in out.iter_mut().zip(x) {
        *a += b * scale;
    }
}

impl Latent {
    pub fn attention(
        &self,
        cache: &mut KvCache,
        packed: &mut [f32],
        c: RotaryDecoderConfig,
        rotations: &[(f32, f32)],
        start: usize,
    ) -> Vec<f32> {
        let rank = self.norm.len();
        let d = c.head_width();
        let half = d / 2;
        let q = c.heads * d;
        let stride = q + half + rank;
        let count = packed.len() / stride;
        let (wk, wv) = self.up.split_at(q / 2 * rank);
        let mut context = vec![0.; count * q];
        let mut scores = Vec::with_capacity((start + count).min(cache.limit));
        let mut latent_query = vec![0.; rank];
        let mut pooled = vec![0.; rank];
        let scale = (d as f32).sqrt().recip();
        for (i, row) in packed.chunks_exact_mut(stride).enumerate() {
            let (queries, rest) = row.split_at_mut(q);
            let (key, latent) = rest.split_at_mut(half);
            let offset = (start + i) * (half / 2);
            let table = &rotations[offset..offset + half / 2];
            rotate(key, table);
            let first = cache.push(start + i, key, &norm(latent, &self.norm, c.epsilon));
            let (old_k, new_k) = cache.keys.split_at(first);
            let (old_z, new_z) = cache.values.split_at(first / half * rank);
            let history = new_z.chunks_exact(rank).chain(old_z.chunks_exact(rank));
            for (h, query) in queries.chunks_exact_mut(d).enumerate() {
                let (content, position) = query.split_at_mut(half);
                rotate(position, table);
                // q^T (Wk z) = (Wk^T q)^T z. Project once per query
                // instead of reconstructing every preceding content key.
                latent_query.fill(0.);
                let keys = wk[h * half * rank..].chunks_exact(rank);
                for (&x, weights) in content.iter().zip(keys) {
                    add_scaled(&mut latent_query, weights, x);
                }
                scores.clear();
                let positions = new_k.chunks_exact(half).chain(old_k.chunks_exact(half));
                for (k, z) in positions.zip(history.clone()) {
                    scores.push((dot(&latent_query, z) + dot(position, k)) * scale);
                }
                let total = softmax_sum(&mut scores);
                pooled.fill(0.);
                for (&p, z) in scores.iter().zip(history.clone()) {
                    add_scaled(&mut pooled, z, p / total);
                }
                // Wv is linear, so apply it once to the weighted latent.
                let out = &mut context[i * q + h * d..i * q + (h + 1) * d];
                for (y, weights) in out.iter_mut().zip(wv[h * d * rank..].chunks_exact(rank)) {
                    *y = dot(&pooled, weights);
                }
            }
        }
        context
    }
}
