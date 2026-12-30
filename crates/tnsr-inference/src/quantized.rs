//! Single-request global rotary attention over resident packed projections.
use super::{TokenSession, rotation_table, session::validate_prompt};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use tnsr_cuda::ptx::rotary::quantized::{Device, LayerWeights, Weights};
pub use tnsr_cuda::ptx::rotary::quantized::{
    MemoryPlan as CudaMemoryPlan, PackedFormat, PackedMatrix, PackedPrefill,
};
use tnsr_nn::RotaryDecoderConfig;

pub struct CudaSession {
    device: Device,
    capacity: usize,
    vocab: usize,
    prompt: Vec<u32>,
    prompt_logits: Vec<f32>,
}

fn bind<'a>(
    config: RotaryDecoderConfig,
    kv_heads: usize,
    mut matrices: BTreeMap<String, Vec<PackedMatrix<'a>>>,
    mut vectors: BTreeMap<String, Vec<Vec<f32>>>,
    capacity: usize,
) -> Result<Weights<'a>> {
    config.parameter_count_with_kv_heads(kv_heads)?;
    ensure!(
        config.heads * config.head_width() == config.width,
        "packed CUDA decoding requires full-width attention"
    );
    ensure!(
        config.layer_loop.is_none() && (1..=1024).contains(&config.layers),
        "packed CUDA does not support repeated layers or depth above 1024"
    );
    ensure!(
        (1..=config.max_sequence).contains(&capacity),
        "invalid CUDA context"
    );
    // Use the same logical roles as the CPU decoder. Preserve the three
    // ordered Q/K/V slices since the packed encodings can differ.
    fn take<T, const N: usize>(map: &mut BTreeMap<String, Vec<T>>, key: &str) -> Result<[T; N]> {
        map.remove(key)
            .with_context(|| format!("missing {key}"))?
            .try_into()
            .map_err(|v: Vec<T>| anyhow::anyhow!("{key}: expected {N} pieces, got {}", v.len()))
    }
    let mut layers = Vec::with_capacity(config.layers);
    for i in 0..config.layers {
        let key = |role: &str| format!("layer.{i}.{role}");
        let [attention_norm] = take(&mut vectors, &key("attn_norm.weight"))?;
        let [ffn_norm] = take(&mut vectors, &key("ffn_norm.weight"))?;
        let [attention_out] = take(&mut matrices, &key("out.weight"))?;
        let [gate] = take(&mut matrices, &key("gate.weight"))?;
        let [up] = take(&mut matrices, &key("up.weight"))?;
        let [down] = take(&mut matrices, &key("down.weight"))?;
        layers.push(LayerWeights {
            attention_norm,
            qkv: take(&mut matrices, &key("qkv.weight"))?,
            biases: take(&mut vectors, &key("qkv.bias"))?,
            attention_out,
            ffn_norm,
            gate_up: [gate, up],
            down,
        });
    }
    let [embedding] = take(&mut matrices, "token.weight")?;
    let [final_norm] = take(&mut vectors, "final_norm.weight")?;
    let [output] = take(&mut matrices, "output.weight")?;
    let weights = Weights {
        width: config.width,
        heads: config.heads,
        kv_heads,
        hidden: config.hidden,
        vocab: config.vocab,
        capacity,
        epsilon: config.epsilon,
        layers,
        embedding,
        final_norm,
        output,
    };
    ensure!(
        matrices.is_empty() && vectors.is_empty(),
        "unexpected packed decoder tensors"
    );
    Ok(weights)
}

/// A checked role binding that borrows the original GGUF matrix bytes.
pub struct CudaPlan<'a> {
    config: RotaryDecoderConfig,
    weights: Weights<'a>,
}

impl<'a> CudaPlan<'a> {
    /// Bind physical slices by logical decoder role. The QKV weight and
    /// bias roles each take Q, K, V in order. All other roles take one slice.
    pub fn new(
        config: RotaryDecoderConfig,
        kv_heads: usize,
        matrices: BTreeMap<String, Vec<PackedMatrix<'a>>>,
        vectors: BTreeMap<String, Vec<Vec<f32>>>,
        capacity: usize,
    ) -> Result<Self> {
        let weights = bind(config, kv_heads, matrices, vectors, capacity)?;
        Ok(Self { config, weights })
    }

    /// Validate all payloads and compute allocation sizes without opening CUDA.
    pub fn memory(&self) -> Result<CudaMemoryPlan> {
        self.weights.plan()
    }

    /// The session owns the device allocations. No host matrix references
    /// are retained after upload.
    pub fn upload(self, reserve_bytes: usize) -> Result<CudaSession> {
        self.upload_with_prefill(reserve_bytes, PackedPrefill::F32)
    }

    /// Select prefill arithmetic once for the lifetime of the KV cache.
    pub fn upload_with_prefill(
        self,
        reserve_bytes: usize,
        prefill: PackedPrefill,
    ) -> Result<CudaSession> {
        let Self { config, weights } = self;
        let capacity = weights.capacity;
        let device = Device::new_with_prefill(weights, reserve_bytes, prefill, || {
            Ok(rotation_table(config, capacity)?
                .into_iter()
                .flat_map(|(sin, cos)| [sin, cos])
                .collect())
        })?;
        Ok(CudaSession {
            device,
            capacity,
            vocab: config.vocab,
            prompt: Vec::new(),
            prompt_logits: Vec::new(),
        })
    }
}

impl CudaSession {
    /// Forget cached positions when changing isolation scopes.
    pub fn reset(&mut self) {
        self.device.reset();
        self.prompt.clear();
        self.prompt_logits.clear();
    }

    fn forward(&mut self, start: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        let result = self.device.forward(start, tokens);
        if result.is_err() {
            self.reset();
        }
        result
    }
}

impl TokenSession for CudaSession {
    fn position(&self) -> usize {
        self.device.position()
    }
    fn capacity(&self) -> usize {
        self.capacity
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        validate_prompt(self, tokens)?;
        if self.prompt == tokens {
            self.device.rewind(tokens.len())?;
            return Ok(self.prompt_logits.clone());
        }
        // Only the end of the preceding prompt has retained logits. Shorter
        // prefix hits must replay their last token before returning scores.
        let shared = tokens[..tokens.len() - 1]
            .iter()
            .zip(&self.prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let logits = self.forward(shared, &tokens[shared..])?;
        self.prompt.clear();
        self.prompt.extend_from_slice(tokens);
        self.prompt_logits.clone_from(&logits);
        Ok(logits)
    }

    fn append(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            !tokens.is_empty()
                && tokens.len() <= self.capacity - self.position()
                && tokens.iter().all(|&t| (t as usize) < self.vocab),
            "invalid CUDA decoder input"
        );
        self.forward(self.position(), tokens)
    }
}
