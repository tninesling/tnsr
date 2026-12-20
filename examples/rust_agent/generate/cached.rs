//! Batch-one CPU evaluation. Cache rotated keys and values by absolute
//! position within each request. Each logical depth has independent state,
//! even when multiple passes use the same physical layer weights.
use super::linear::Linear;
use anyhow::{Result, ensure};
use tnsr::nn::{RotaryDecoder, RotaryDecoderConfig};

struct Layer {
    attention_norm: Vec<f32>,
    qkv: Linear,
    out: Linear,
    ffn_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

#[derive(Default)]
struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub(super) struct Decoder {
    config: RotaryDecoderConfig,
    embeddings: Vec<f32>,
    output: Linear,
    layers: Vec<Layer>,
    steps: Vec<(usize, KvCache)>,
    final_norm: Vec<f32>,
    rotations: Vec<(f32, f32)>,
    position: usize,
    prompt: Vec<u32>,
    prompt_logits: Vec<f32>,
}

fn norm(x: &[f32], scale: &[f32], epsilon: f32) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    let width = scale.len() as f32;
    for row in x.chunks_exact(scale.len()) {
        // Match SimpleExecutor's FP32 ReduceMean, including order of division.
        let mean: f32 = row.iter().map(|v| v * v / width).sum();
        let inv = ((mean + epsilon).ln() * -0.5).exp();
        y.extend(row.iter().zip(scale).map(|(v, s)| v * inv * s));
    }
    y
}

fn rotate(x: &mut [f32], table: &[(f32, f32)]) {
    for head in x.chunks_exact_mut(2 * table.len()) {
        let (left, right) = head.split_at_mut(table.len());
        for ((a, b), &(sin, cos)) in left.iter_mut().zip(right).zip(table) {
            (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
        }
    }
}

impl KvCache {
    fn attention(
        &mut self,
        packed: &mut [f32],
        c: RotaryDecoderConfig,
        rotations: &[(f32, f32)],
    ) -> Vec<f32> {
        let w = c.width;
        let d = w / c.heads;
        let start = self.keys.len() / w;
        let mut context = vec![0.; packed.len() / 3];
        let mut scores = Vec::with_capacity(start + context.len() / w);
        for (i, row) in packed.chunks_exact_mut(3 * w).enumerate() {
            let (q, kv) = row.split_at_mut(w);
            let (k, v) = kv.split_at_mut(w);
            let offset = (start + i) * (d / 2);
            let table = &rotations[offset..offset + d / 2];
            rotate(q, table);
            rotate(k, table);
            self.keys.extend_from_slice(k);
            self.values.extend_from_slice(v);
            for (h, query) in q.chunks_exact(d).enumerate() {
                let range = h * d..(h + 1) * d;
                scores.clear();
                for key in self.keys.chunks_exact(w) {
                    let dot: f32 = query
                        .iter()
                        .zip(&key[range.clone()])
                        .map(|(a, b)| a * b)
                        .sum();
                    scores.push(dot * (d as f32).sqrt().recip());
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for x in &mut scores {
                    *x = (*x - max).exp();
                }
                let total = scores.iter().sum::<f32>();
                let out = &mut context[i * w + h * d..i * w + (h + 1) * d];
                for (&p, value) in scores.iter().zip(self.values.chunks_exact(w)) {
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

impl Layer {
    fn apply(
        &self,
        cache: &mut KvCache,
        x: &mut [f32],
        c: RotaryDecoderConfig,
        rotations: &[(f32, f32)],
    ) {
        let mut qkv = self.qkv.project(&norm(x, &self.attention_norm, c.epsilon));
        let context = cache.attention(&mut qkv, c, rotations);
        for (v, y) in x.iter_mut().zip(self.out.project(&context)) {
            *v += y;
        }
        let normalized = norm(x, &self.ffn_norm, c.epsilon);
        let mut gate = self.gate.project(&normalized);
        for (v, u) in gate.iter_mut().zip(self.up.project(&normalized)) {
            let z = (-v.abs()).exp();
            let sigmoid = if *v < 0. { z } else { 1. } / (1. + z);
            *v = (*v * sigmoid) * u;
        }
        for (v, y) in x.iter_mut().zip(self.down.project(&gate)) {
            *v += y;
        }
    }
}

impl Decoder {
    pub fn new(model: &RotaryDecoder) -> Result<Self> {
        let config = model.config();
        let order = config.layer_order()?;
        let mut steps = Vec::new();
        steps.try_reserve_exact(order.len())?;
        steps.extend(order.into_iter().map(|index| (index, KvCache::default())));
        let w = config.width;
        let hidden = config.hidden;
        let params = model.parameters();
        let embeddings = params.get("token.weight", &[config.vocab, w])?.values()?;
        let output = Linear::new(&embeddings, w);
        let final_norm = params.get("final_norm.weight", &[w])?.values()?;
        let mut layers = Vec::new();
        for i in 0..config.layers {
            let get = |part: &str, shape: &[usize]| {
                params
                    .get(&format!("layer.{i}.{part}.weight"), shape)?
                    .values()
            };
            let linear = |part: &str, rows: usize, cols: usize| -> Result<Linear> {
                Ok(Linear::new(&get(part, &[rows, cols])?, cols))
            };
            layers.push(Layer {
                attention_norm: get("attn_norm", &[w])?,
                qkv: linear("qkv", 3 * w, w)?,
                out: linear("out", w, w)?,
                ffn_norm: get("ffn_norm", &[w])?,
                gate: linear("gate", hidden, w)?,
                up: linear("up", hidden, w)?,
                down: linear("down", w, hidden)?,
            });
        }
        let half = w / config.heads / 2;
        let mut rotations = Vec::new();
        for pos in 0..config.max_sequence {
            for i in 0..half {
                let freq = f64::from(config.theta).powf(-(i as f64) / half as f64);
                let (sin, cos) = (pos as f64 * freq).sin_cos();
                rotations.push((sin as f32, cos as f32));
            }
        }
        Ok(Self {
            config,
            embeddings,
            output,
            layers,
            steps,
            final_norm,
            rotations,
            position: 0,
            prompt: Vec::new(),
            prompt_logits: Vec::new(),
        })
    }

    pub fn reset(&mut self) {
        self.position = 0;
        self.prompt.clear();
        self.prompt_logits.clear();
        for (_, cache) in &mut self.steps {
            cache.keys.clear();
            cache.values.clear();
        }
    }

    /// Rewind to the exact same prefix when sampling multiple answers. Only
    /// prompt state survives. Neither response tokens nor RNG state are shared.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if !tokens.is_empty() && tokens == self.prompt {
            self.position = tokens.len();
            let len = self.position * self.config.width;
            for (_, cache) in &mut self.steps {
                cache.keys.truncate(len);
                cache.values.truncate(len);
            }
            return Ok(self.prompt_logits.clone());
        }
        self.reset();
        let logits = self.append(tokens)?;
        self.prompt.extend_from_slice(tokens);
        self.prompt_logits.clone_from(&logits);
        Ok(logits)
    }

    pub fn append(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = self.config;
        ensure!(
            !tokens.is_empty()
                && tokens.len() <= c.max_sequence - self.position
                && tokens.iter().all(|&t| (t as usize) < c.vocab),
            "invalid decoder input"
        );
        let mut x = Vec::with_capacity(c.width * tokens.len());
        for &token in tokens {
            let start = token as usize * c.width;
            x.extend_from_slice(&self.embeddings[start..start + c.width]);
        }
        for (index, cache) in &mut self.steps {
            self.layers[*index].apply(cache, &mut x, c, &self.rotations);
        }
        self.position += tokens.len();
        let last = &x[x.len() - c.width..];
        Ok(self
            .output
            .project(&norm(last, &self.final_norm, c.epsilon)))
    }
}

#[test]
fn looped_checkpoint_matches_graph_after_chunking_and_reset() -> Result<()> {
    use super::reference;
    use std::{fs, path::PathBuf};
    use tnsr::{nn::LayerLoop, parameters::NamedParameters};

    let config = RotaryDecoderConfig {
        vocab: 37,
        width: 12,
        heads: 3,
        hidden: 27,
        layers: 4,
        layer_loop: Some(LayerLoop {
            start: 1,
            end: 3,
            repeats: 3,
        }),
        max_sequence: 8,
        ..RotaryDecoderConfig::RUST_126M
    };
    let model = RotaryDecoder::new(config, 42)?;
    let path = PathBuf::from("target").join(format!("cached-loop-{}", rand::random::<u64>()));
    model
        .parameters()
        .save(&path, serde_json::to_value(config)?)?;
    let (params, metadata) = NamedParameters::load(&path)?;
    fs::remove_dir_all(path)?;
    let restored = RotaryDecoder::from_parameters(serde_json::from_value(metadata)?, params)?;
    let mut decoder = Decoder::new(&restored)?;
    assert_eq!(decoder.layers.len(), config.layers);
    assert_eq!(
        decoder.steps.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        [0, 1, 2, 1, 2, 1, 2, 3]
    );
    let ids = [2, 9, 11, 15, 2, 6, 21, 30];
    for ends in [&[4, 7, 8][..], &[1, 2, 3, 8], &[8]] {
        decoder.reset();
        let mut start = 0;
        for &end in ends {
            let actual = decoder.append(&ids[start..end])?;
            let expected = reference(&model, &ids[..end])?;
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-5, "prefix={end} cached={a} graph={b}");
            }
            for (_, cache) in &decoder.steps {
                assert_eq!(cache.keys.len(), end * config.width);
                assert_eq!(cache.values.len(), end * config.width);
            }
            start = end;
        }
        assert!(decoder.append(&[0]).is_err());
    }
    Ok(())
}
