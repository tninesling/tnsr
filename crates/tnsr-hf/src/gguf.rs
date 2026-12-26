//! Map GGUF tensor names and rotary conventions onto the same physical roles
//! used by HF. Keep projections in the original backing allocation.
use super::*;
use std::sync::Arc;
use tnsr_inference::Matrix;
use tnsr_io::gguf::{Gguf, GgufTensor};

struct Rows {
    shape: [usize; 2],
    pieces: Vec<(GgufTensor, Option<usize>)>,
}

impl Matrix for Rows {
    fn shape(&self) -> [usize; 2] {
        self.shape
    }

    fn row(&self, mut index: usize) -> Result<Vec<f32>> {
        for (tensor, rotary) in &self.pieces {
            let rows = tensor.shape()[0];
            if index < rows {
                // llama.cpp uses adjacent Llama pairs. Qwen2 uses half-split
                // heads, so its Q/K projections and biases need no permutation.
                if let Some(heads) = rotary {
                    let d = rows / heads;
                    let half = d / 2;
                    index = index / d * d + index % half * 2 + index % d / half;
                }
                return tensor.row(index);
            }
            index -= rows;
        }
        anyhow::bail!("projection row out of bounds")
    }
}

pub(super) fn specification(
    meta: &tnsr_io::gguf::Metadata,
    shapes: BTreeMap<&str, &[usize]>,
) -> Result<(ModelSpec, u32)> {
    let arch = meta
        .get("general.architecture")
        .and_then(Value::as_str)
        .context("missing GGUF architecture")?;
    ensure!(
        matches!(arch, "llama" | "qwen2"),
        "unsupported GGUF architecture {arch}"
    );
    let key = |k: &str| format!("{arch}.{k}");
    let number = |k: &str| -> Result<usize> {
        Ok(usize::try_from(
            meta.get(&key(k))
                .and_then(Value::as_u64)
                .with_context(|| format!("missing {k}"))?,
        )?)
    };
    let float = |k: &str| -> Result<f32> {
        Ok(serde_json::from_value(
            meta.get(&key(k))
                .with_context(|| format!("missing {k}"))?
                .clone(),
        )?)
    };
    ensure!(
        !meta.keys().any(|k| k.starts_with(&key("rope.scaling.")))
            && !meta.contains_key(&key("attention.sliding_window")),
        "unsupported GGUF window or RoPE scaling"
    );
    let vocab = *shapes
        .get("token_embd.weight")
        .context("missing embeddings")?
        .first()
        .context("missing vocabulary")?;
    let config = RotaryDecoderConfig {
        vocab,
        layers: number("block_count")?,
        layer_loop: None,
        width: number("embedding_length")?,
        head_dim: None,
        heads: number("attention.head_count")?,
        hidden: number("feed_forward_length")?,
        max_sequence: number("context_length")?,
        theta: float("rope.freq_base")?,
        epsilon: float("attention.layer_norm_rms_epsilon")?,
    };
    let spec = ModelSpec {
        config,
        kv_heads: number("attention.head_count_kv")?,
        tied: !shapes.contains_key("output.weight"),
        qkv_bias: arch == "qwen2",
    };
    let roles = spec.bindings()?;
    ensure!(roles.len() == shapes.len(), "unexpected GGUF tensors");
    for role in roles {
        let shape = shapes
            .get(role.gguf.as_str())
            .with_context(|| format!("missing {}", role.gguf))?;
        ensure!(*shape == role.shape, "wrong dimensions for {}", role.gguf);
    }
    let eos = u32::try_from(
        meta.get("tokenizer.ggml.eos_token_id")
            .and_then(Value::as_u64)
            .context("missing GGUF EOS")?,
    )?;
    ensure!(usize::try_from(eos)? < vocab, "invalid GGUF EOS");
    Ok((spec, eos))
}

fn decoder(mut file: Gguf, spec: ModelSpec) -> Result<Decoder> {
    let mut matrices: BTreeMap<String, Rows> = BTreeMap::new();
    let mut vectors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for role in spec.bindings()? {
        let tensor = file
            .tensors
            .remove(&role.gguf)
            .context("missing projection")?;
        if role.shape.len() == 1 {
            vectors
                .entry(role.target)
                .or_default()
                .extend(tensor.to_f32()?);
        } else {
            let m = matrices.entry(role.target).or_insert_with(|| Rows {
                shape: [0, role.shape[1]],
                pieces: vec![],
            });
            m.shape[0] += role.shape[0];
            m.pieces.push((
                tensor,
                if spec.qkv_bias {
                    None
                } else {
                    role.rotary_heads
                },
            ));
        }
    }
    let matrices = matrices
        .into_iter()
        .map(|(k, v)| (k, Arc::new(v) as Arc<dyn Matrix>))
        .collect();
    Decoder::from_matrices(spec.config, spec.kv_heads, matrices, vectors)
}

pub(super) fn load(path: &Path) -> Result<Model> {
    let bytes = fs::read(path)?;
    let revision = sha(&bytes);
    let file = Gguf::decode(bytes)?;
    if ptq::is_native(&file.metadata) {
        return ptq::load(file, revision);
    }
    let shapes = file
        .tensors
        .iter()
        .map(|(k, v)| (k.as_str(), v.shape()))
        .collect();
    let (spec, eos) = specification(&file.metadata, shapes)?;
    let (tokenizer, template) = if spec.qkv_bias {
        let template = file
            .metadata
            .get("tokenizer.chat_template")
            .and_then(Value::as_str)
            .context("missing GGUF template")?
            .to_string();
        (qwen::tokenizer(&file.metadata)?, template)
    } else {
        let root = path.parent().context("missing parent")?;
        let tok = fs::read(root.join("tokenizer.json"))?;
        ensure!(
            file.metadata.get("tnsr.tokenizer_sha256") == Some(&Value::String(sha(&tok))),
            "missing or changed GGUF tokenizer sidecar"
        );
        let meta = json(&root.join("tokenizer_config.json"))?;
        let template = meta["chat_template"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        ensure!(
            file.metadata.get("tokenizer.chat_template") == Some(&Value::String(template.clone())),
            "GGUF template mismatch"
        );
        (
            Tokenizer::from_bytes(tok).map_err(|e| anyhow::anyhow!("{e}"))?,
            template,
        )
    };
    check_tokenizer(&tokenizer, spec, eos)?;
    Ok(Model {
        // Only tensor descriptors are copied. All views share the packed bytes.
        #[cfg(feature = "cuda")]
        packed: (spec.qkv_bias && !spec.tied).then(|| (spec, file.tensors.clone())),
        decoder: decoder(file, spec)?,
        tokenizer,
        template,
        eos,
        revision,
    })
}

#[cfg(test)]
#[test]
fn rotary_row_mapping_inverts_export() -> Result<()> {
    let mut tensors = TensorMap::new();
    let values: Vec<_> = (0..16)
        .map(|i| f32::from(u16::try_from(export::row_index(i, 16, 2)).unwrap()))
        .collect();
    tensors.insert(
        "q".into(),
        tnsr_io::TensorView::from_f32(vec![16, 1], &values)?,
    );
    let gg = Gguf::decode(tnsr_io::gguf::encode(&BTreeMap::new(), &tensors)?)?;
    let rows = Rows {
        shape: [16, 1],
        pieces: vec![(gg.tensors["q"].clone(), Some(2))],
    };
    for i in 0..16 {
        assert_eq!(rows.row(i)?, [f32::from(u16::try_from(i)?)]);
    }
    Ok(())
}

/// Replay the same packed model and raw IDs across builds, independent of
/// formatting and sampling. Compare the entire output hash before timings.
#[cfg(test)]
#[test]
#[ignore = "set TNSR_BENCH_GGUF to a local model and run in release mode"]
fn packed_projection_timing() -> Result<()> {
    use std::time::Instant;
    let path = std::env::var_os("TNSR_BENCH_GGUF").context("expected TNSR_BENCH_GGUF")?;
    let model = Model::load(Path::new(&path))?;
    let tokens: Vec<u32> = (1..=32).collect();
    let mut decoder = model.session();
    let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
    let mut times = Vec::new();
    for trial in 0..4 {
        decoder.reset();
        let start = Instant::now();
        let logits = decoder.prefill(&tokens)?;
        let prefill = start.elapsed();
        let start = Instant::now();
        let next = decoder.append(&[7])?;
        let decode = start.elapsed();
        if trial > 0 {
            times.push((prefill, decode));
        }
        let bytes: Vec<_> = logits
            .into_iter()
            .chain(next)
            .flat_map(f32::to_le_bytes)
            .collect();
        digest.update(&bytes);
    }
    eprintln!(
        "revision={} logits={:?} (prefill,decode)={times:?}",
        model.revision(),
        digest.finish()
    );
    Ok(())
}
