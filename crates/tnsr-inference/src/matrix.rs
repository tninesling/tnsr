//! Bounded CPU execution for immutable, externally encoded matrices.
use super::{AttentionPlan, Decoder, Layer, PackedModel, global_windows, linear, rotation_table};
use anyhow::{Context, Result, ensure};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};
use tnsr_nn::RotaryDecoderConfig;

/// Immutable row-major projection. Implementations own their backing storage
/// and decode only the requested output row into temporary FP32 values.
pub trait Matrix: Send + Sync {
    fn shape(&self) -> [usize; 2];
    fn row(&self, index: usize) -> Result<Vec<f32>>;
}

// One bounded pool shared by concurrent sessions. If worker creation is
// unavailable the same projection remains usable on the caller thread.
fn workers() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().ok()?.get().min(8);
        if n < 2 {
            return None;
        }
        ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("tnsr-rows-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

// Vectorize across token positions, preserving the original FP32 reduction
// order within each dot product. Each decoded row serves the entire chunk.
const LANES: usize = 8;
type Tile = [f32; LANES];

fn columns(input: &[f32], width: usize) -> Result<Vec<Tile>> {
    let groups = (input.len() / width).div_ceil(LANES);
    let mut data = Vec::new();
    let count = groups
        .checked_mul(width)
        .context("projection tile overflow")?;
    data.try_reserve_exact(count)?;
    data.resize(count, [0.; LANES]);
    for (pos, token) in input.chunks_exact(width).enumerate() {
        let group = &mut data[pos / LANES * width..];
        for (col, &value) in group.iter_mut().zip(token) {
            col[pos % LANES] = value;
        }
    }
    Ok(data)
}

fn multiply(weights: &[f32], input: &[Tile], result: &mut [f32]) {
    for (group, dest) in input
        .chunks_exact(weights.len())
        .zip(result.chunks_mut(LANES))
    {
        // Match the scalar f32 sum identity, including signed zero.
        let mut sums = [-0.0; LANES];
        for (&weight, column) in weights.iter().zip(group) {
            for k in 0..LANES {
                sums[k] += weight * column[k];
            }
        }
        dest.copy_from_slice(&sums[..dest.len()]);
    }
}

pub(super) struct Rows {
    source: Arc<dyn Matrix>,
    shape: [usize; 2],
    name: String,
}

impl Rows {
    fn bind(source: Arc<dyn Matrix>, name: &str, shape: [usize; 2]) -> Result<Self> {
        ensure!(
            source.shape() == shape,
            "{name}: expected {shape:?}, got {:?}",
            source.shape()
        );
        Ok(Self {
            source,
            shape,
            name: name.into(),
        })
    }

    fn read(&self, i: usize) -> Result<Vec<f32>> {
        let row = self
            .source
            .row(i)
            .with_context(|| format!("{} row {i}", self.name))?;
        ensure!(
            row.len() == self.shape[1] && row.iter().all(|x| x.is_finite()),
            "{}: invalid row {i}",
            self.name
        );
        Ok(row)
    }

    fn project(&self, x: &[f32]) -> Result<Vec<f32>> {
        let [out, input] = self.shape;
        let rows = x.len() / input;
        let size = rows.checked_mul(out).context("projection size overflow")?;
        let mut projected = Vec::new();
        projected.try_reserve_exact(size)?;
        projected.resize(size, 0.);
        let packed = if rows == 1 {
            Vec::new()
        } else {
            columns(x, input)?
        };
        let project = |(i, target): (usize, &mut [f32])| -> Result<()> {
            let weights = self.read(i)?;
            if rows == 1 {
                target[0] = x.iter().zip(weights).map(|(a, b)| a * b).sum();
            } else {
                multiply(&weights, &packed, target);
            }
            Ok(())
        };
        let pool = (out.saturating_mul(input) >= 128 * 1024)
            .then(workers)
            .flatten();
        if let Some(pool) = pool {
            pool.install(|| {
                projected
                    .par_chunks_exact_mut(rows)
                    .with_min_len(16)
                    .enumerate()
                    .try_for_each(project)
            })?;
        } else {
            projected
                .chunks_exact_mut(rows)
                .enumerate()
                .try_for_each(project)?;
        }
        if rows == 1 {
            return Ok(projected);
        }
        let mut result = Vec::new();
        result.try_reserve_exact(size)?;
        result.resize(size, 0.);
        for (i, group) in projected.chunks_exact(rows).enumerate() {
            for (dest, &value) in result.chunks_exact_mut(out).zip(group) {
                dest[i] = value;
            }
        }
        Ok(result)
    }
}

pub(super) enum Embedding {
    Dense(Vec<f32>),
    Rows(Rows),
}

impl Embedding {
    pub(super) fn append(&self, x: &mut Vec<f32>, token: usize, width: usize) -> Result<()> {
        match self {
            Self::Dense(data) => x.extend_from_slice(&data[token * width..(token + 1) * width]),
            Self::Rows(matrix) => x.extend_from_slice(&matrix.read(token)?),
        }
        Ok(())
    }
}

pub(super) enum Projection {
    Dense(linear::Linear),
    Rows(Rows),
}

impl Projection {
    pub(super) fn new(data: &[f32], width: usize) -> Self {
        Self::Dense(linear::Linear::new(data, width))
    }

    pub(super) fn project(&self, x: &[f32]) -> Result<Vec<f32>> {
        match self {
            Self::Dense(linear) => Ok(linear.project(x)),
            Self::Rows(matrix) => matrix.project(x),
        }
    }
}

impl Decoder {
    /// Bind global causal layers in native role order without allocating a
    /// dense copy of the model. Output weights default to the token embedding.
    /// If present, QKV biases are required on every physical layer.
    pub fn from_matrices(
        config: RotaryDecoderConfig,
        kv_heads: usize,
        matrices: BTreeMap<String, Arc<dyn Matrix>>,
        vectors: BTreeMap<String, Vec<f32>>,
    ) -> Result<Self> {
        Self::from_matrices_with_windows(
            config,
            kv_heads,
            &global_windows(config)?,
            matrices,
            vectors,
        )
    }

    /// Bind the same roles as [Self::from_matrices] with one attention window
    /// per logical layer, as in [Self::with_windows]. Repeated passes share
    /// matrix storage but each has its own window and KV cache.
    pub fn from_matrices_with_windows(
        config: RotaryDecoderConfig,
        kv_heads: usize,
        windows: &[Option<usize>],
        mut matrices: BTreeMap<String, Arc<dyn Matrix>>,
        mut vectors: BTreeMap<String, Vec<f32>>,
    ) -> Result<Self> {
        let AttentionPlan { kv_width, steps } = AttentionPlan::new(config, kv_heads, windows)?;
        let w = config.width;
        let hidden = config.hidden;
        let q = config.heads * config.head_width();
        let qkv = q + 2 * kv_width;
        let embedding = matrices
            .remove("token.weight")
            .context("missing token.weight")?;
        let output = matrices
            .remove("output.weight")
            .unwrap_or_else(|| Arc::clone(&embedding));
        let embeddings = Embedding::Rows(Rows::bind(embedding, "token.weight", [config.vocab, w])?);
        let output = Projection::Rows(Rows::bind(output, "output.weight", [config.vocab, w])?);
        let biases = vectors.contains_key("layer.0.qkv.bias");
        let mut vector = |name: &str, length| -> Result<Vec<f32>> {
            let v = vectors
                .remove(name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                v.len() == length && v.iter().all(|x| x.is_finite()),
                "invalid {name}"
            );
            Ok(v)
        };
        let final_norm = vector("final_norm.weight", w)?;
        let mut layers = Vec::new();
        for i in 0..config.layers {
            let mut linear = |part: &str, shape| -> Result<Projection> {
                let name = format!("layer.{i}.{part}.weight");
                let matrix = matrices
                    .remove(&name)
                    .with_context(|| format!("missing {name}"))?;
                Ok(Projection::Rows(Rows::bind(matrix, &name, shape)?))
            };
            layers.push(Layer {
                attention_norm: vector(&format!("layer.{i}.attn_norm.weight"), w)?,
                qkv: linear("qkv", [qkv, w])?,
                latent: None,
                qkv_bias: biases
                    .then(|| vector(&format!("layer.{i}.qkv.bias"), qkv))
                    .transpose()?,
                out: linear("out", [w, q])?,
                ffn_norm: vector(&format!("layer.{i}.ffn_norm.weight"), w)?,
                gate: linear("gate", [hidden, w])?,
                up: linear("up", [hidden, w])?,
                down: linear("down", [w, hidden])?,
            });
        }
        ensure!(
            matrices.is_empty() && vectors.is_empty(),
            "unexpected decoder parameters"
        );
        let weights = PackedModel {
            embeddings,
            output,
            layers,
            final_norm,
            rotations: rotation_table(config, config.max_sequence)?,
        };
        Ok(Self::empty(config, Arc::new(weights), steps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Counted {
        calls: AtomicUsize,
        rows: Vec<Vec<f32>>,
    }

    impl Matrix for Counted {
        fn shape(&self) -> [usize; 2] {
            [self.rows.len(), self.rows[0].len()]
        }
        fn row(&self, i: usize) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.rows[i].clone())
        }
    }

    #[test]
    fn tied_grouped_rows_match_dense_hybrid_loop_and_cache() -> Result<()> {
        compare_grouped_rows(16)?;
        compare_grouped_rows(32)
    }

    fn compare_grouped_rows(width: usize) -> Result<()> {
        use tnsr_nn::{LayerLoop, RotaryDecoder};

        let config = RotaryDecoderConfig {
            vocab: 37,
            width,
            heads: 4,
            head_dim: Some(4),
            hidden: 21,
            layers: 2,
            layer_loop: Some(LayerLoop {
                start: 0,
                end: 2,
                repeats: 2,
            }),
            max_sequence: 13,
            ..RotaryDecoderConfig::RUST_126M
        };
        let model = RotaryDecoder::new_grouped(config, 2, 42)?;
        let mut matrices: BTreeMap<String, Arc<dyn Matrix>> = BTreeMap::new();
        let mut vectors = BTreeMap::new();
        for (name, entry) in model.parameters().iter() {
            let data = entry.parameter.values()?;
            if let &[_, width] = entry.parameter.shape().as_slice() {
                let rows = data.chunks_exact(width).map(<[f32]>::to_vec).collect();
                matrices.insert(
                    name.to_owned(),
                    Arc::new(Counted {
                        rows,
                        calls: AtomicUsize::new(0),
                    }),
                );
            } else {
                vectors.insert(name.to_owned(), data);
            }
        }
        let bind = |heads, windows: &[Option<usize>]| {
            Decoder::from_matrices_with_windows(
                config,
                heads,
                windows,
                matrices.clone(),
                vectors.clone(),
            )
        };
        let windows = [Some(2), None, Some(4), Some(100)];
        assert!(bind(2, &windows[..config.layers]).is_err());
        assert!(bind(2, &[Some(0); 4]).is_err());
        assert!(bind(3, &windows).is_err());
        let mut rows = bind(2, &windows)?;
        let mut dense = Decoder::with_windows(&model, &windows)?;
        let (Embedding::Rows(token), Projection::Rows(output)) =
            (&rows.weights.embeddings, &rows.weights.output)
        else {
            anyhow::bail!("expected row-backed vocabulary");
        };
        assert!(Arc::ptr_eq(&token.source, &output.source));
        assert_eq!(
            rows.steps
                .iter()
                .map(|(i, c)| (*i, c.width, c.limit))
                .collect::<Vec<_>>(),
            [(0, 8, 2), (1, 8, 13), (0, 8, 4), (1, 8, 13)]
        );

        let prompt = [1, 2, 3, 4, 5, 6];
        let expected = dense.prefill(&prompt)?;
        assert_eq!(rows.prefill_chunked(&prompt, 3)?, expected);
        let mut global = Decoder::from_matrices(config, 2, matrices, vectors)?;
        assert_eq!(
            global.prefill(&prompt)?,
            Decoder::new(&model)?.prefill(&prompt)?
        );
        assert_ne!(global.prefill(&prompt)?, expected);
        assert_eq!(rows.append(&[7, 8])?, dense.append(&[7, 8])?);
        assert_eq!(rows.append(&[9])?, dense.append(&[9])?);
        assert_eq!(
            rows.cache_bytes(),
            (2 + 9 + 4 + 9) * 8 * 2 * size_of::<f32>()
        );
        assert_eq!(rows.allocated_cache_bytes(), dense.allocated_cache_bytes());
        for ((_, a), (_, b)) in rows.steps.iter().zip(&dense.steps) {
            assert_eq!(a.keys, b.keys);
            assert_eq!(a.values, b.values);
        }
        // Wrapped rings cannot reuse an evicted prefix after a branch.
        let changed = [1, 2, 3, 4, 8, 9];
        assert_eq!(rows.prefill(&changed)?, dense.fork().append(&changed)?);
        assert_eq!(rows.reused_tokens(), 0);
        Ok(())
    }

    #[test]
    fn tiled_projection_matches_scalar_and_read_count_is_independent_of_tokens() -> Result<()> {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(77);
        // Exercise uneven output splits over the parallel threshold.
        let mut values = || {
            (0..1024)
                .map(|_| rng.random_range(-1.0_f32..1.))
                .collect::<Vec<_>>()
        };
        let mut rows: Vec<_> = (0..131).map(|_| values()).collect();
        rows[0].fill(-0.0);
        let source = Arc::new(Counted {
            calls: AtomicUsize::new(0),
            rows,
        });
        let matrix = Rows::bind(source.clone(), "test", source.shape())?;
        for count in [1, 2, 8, 9, 31] {
            let mut x: Vec<_> = (0..count).flat_map(|_| values()).collect();
            x[..1024].fill(1.);
            let actual = matrix.project(&x)?;
            assert_eq!(source.calls.swap(0, Ordering::Relaxed), source.rows.len());
            for (input, outputs) in x.chunks_exact(1024).zip(actual.chunks_exact(131)) {
                for (row, &got) in source.rows.iter().zip(outputs) {
                    let expected: f32 = input.iter().zip(row).map(|(a, b)| a * b).sum();
                    assert_eq!(got.to_bits(), expected.to_bits());
                }
            }
        }
        Ok(())
    }
}
