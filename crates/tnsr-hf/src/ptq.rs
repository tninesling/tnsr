//! Weight-only post-training export. GGUF supplies the physical tensor
//! encodings. The tnsr architecture keeps native names and logical depth.
mod report;
mod score;
pub use score::{Score, score};
#[cfg(test)]
mod tests;

use super::*;
use serde_json::json;
use std::{io::Write, sync::Arc};
use tnsr_core::quantization::{QatSchedule, WeightFormat, WeightPolicy};
use tnsr_inference::Matrix;
use tnsr_io::{
    Bundle,
    gguf::{Encoding, Gguf, GgufTensor, Header, Metadata, encode_with_policy},
};
use tnsr_lm::ModelConfig;

#[derive(clap::Args)]
pub struct Quantize {
    /// Verified rust-lm, rust-grpo or rust-qat Safetensors bundle.
    pub source: std::path::PathBuf,
    /// Native v1 tokenizer.json or its directory.
    pub tokenizer: std::path::PathBuf,
    /// New GGUF file outside the checkpoint.
    pub to: std::path::PathBuf,
    /// Set all aligned matrices to f32, q8_0 or q4_0. Defaults to the
    /// checkpoint policy for rust-qat, otherwise q8_0.
    #[arg(long)]
    pub format: Option<WeightFormat>,
    /// Override the tied token embedding and output projection only.
    #[arg(long)]
    pub embedding_format: Option<WeightFormat>,
    /// Reject the export if any packed matrix exceeds this weight RMSE.
    #[arg(long)]
    pub max_rmse: Option<f64>,
}

fn export_policy(
    args: &Quantize,
    application: &str,
    state: Option<&Value>,
) -> Result<WeightPolicy> {
    let mut policy = if application == "rust-qat" {
        let qat = &state.context("missing rust-qat state")?["qat"];
        serde_json::from_value::<QatSchedule>(qat.clone())
            .context("invalid QAT schedule")?
            .policy
    } else {
        WeightPolicy {
            matrices: WeightFormat::Q8_0,
            embedding: WeightFormat::Q8_0,
        }
    };
    if let Some(format) = args.format {
        policy = WeightPolicy {
            matrices: format,
            embedding: format,
        };
    }
    if let Some(embedding) = args.embedding_format {
        policy.embedding = embedding;
    }
    Ok(policy)
}

pub(super) fn is_native(meta: &Metadata) -> bool {
    meta.get("general.architecture").and_then(Value::as_str) == Some("tnsr")
}

fn field<'a>(meta: &'a Metadata, name: &str) -> Result<&'a str> {
    meta.get(name)
        .and_then(Value::as_str)
        .with_context(|| format!("missing {name}"))
}

// QAT also reads native training configs. Only GGUF requires an inference
// adapter, so keep this check separate from the training loader.
fn gguf_config(bytes: &[u8]) -> Result<ModelConfig> {
    let c = config(bytes)?;
    ensure!(
        c.attention.mla_rank.is_none(),
        "native GGUF does not support MLA projections"
    );
    Ok(c)
}

pub(super) fn config(bytes: &[u8]) -> Result<ModelConfig> {
    let value = tnsr_io::parse_json(bytes)?;
    let c: ModelConfig = serde_json::from_value(value.clone())?;
    ensure!(
        c.effective_layers()? <= 1024,
        "unsupported native inference depth"
    );
    c.parameter_count()?;
    // Flattened configs can otherwise silently ignore new architectural flags.
    let known = serde_json::to_value(c)?;
    for key in value.as_object().context("expected config object")?.keys() {
        ensure!(
            known.get(key).is_some() || matches!(key.as_str(), "layer_loop" | "attention"),
            "unsupported native config key {key}"
        );
    }
    Ok(c)
}

fn layout<'a>(
    meta: &Metadata,
    tensors: impl Iterator<Item = (&'a str, &'a [usize], Encoding)>,
) -> Result<(ModelConfig, WeightPolicy)> {
    let matrices: WeightFormat = field(meta, "tnsr.format")?.parse()?;
    let embedding = match meta.get("tnsr.version").and_then(Value::as_u64) {
        Some(1) if !meta.contains_key("tnsr.embedding_format") => matrices,
        Some(2) => {
            let format = field(meta, "tnsr.embedding_format")?.parse()?;
            ensure!(
                format != matrices,
                "expected a mixed policy in native GGUF v2"
            );
            format
        }
        _ => anyhow::bail!("unknown or ambiguous native GGUF version"),
    };
    let policy = WeightPolicy {
        matrices,
        embedding,
    };
    let c = gguf_config(field(meta, "tnsr.config")?.as_bytes())?;
    let mut expected: BTreeMap<_, _> = c.parameter_shapes(c.kv_heads())?.into_iter().collect();
    for (name, shape, encoding) in tensors {
        let wanted = expected
            .remove(name)
            .with_context(|| format!("unexpected weight {name}"))?;
        let kind = Encoding::from(policy.for_tensor(name, &wanted));
        ensure!(
            shape == wanted && encoding == kind,
            "{name}: expected {wanted:?} {kind:?}, got {shape:?} {encoding:?}"
        );
    }
    ensure!(
        expected.is_empty(),
        "missing native weights {:?}",
        expected.keys()
    );
    Ok((c, policy))
}

pub(super) fn inspect(header: &Header, len: usize) -> Result<Value> {
    let (c, policy) = layout(
        &header.metadata,
        header
            .tensors
            .iter()
            .map(|(name, t)| (name.as_str(), t.shape.as_slice(), t.encoding)),
    )?;
    let mut counts = BTreeMap::<_, usize>::new();
    for t in header.tensors.values() {
        *counts.entry(format!("{:?}", t.encoding)).or_default() += 1;
    }
    Ok(json!({
        "container":"gguf","architecture":"tnsr","config":c,"weight_file_bytes":len,
        "policy":policy,"encodings": counts,"context":c.max_sequence,"layers":c.layers,
        "logical_layers":c.effective_layers()?,"tied_output":true,"kv_heads":c.kv_heads(),
        "cpu_kv_bytes_at_capacity":c.kv_elements(c.max_sequence)?.checked_mul(4).context("KV overflow")?,
        "source_model_sha256":field(&header.metadata,"tnsr.source_model_sha256")?,
        "cpu_decoder":"roles validated, tokenizer and payloads require load",
        "cuda_decoder":false,"cuda_layout_supported":false,"training_state":false
    }))
}

struct NativeMatrix(GgufTensor);

impl Matrix for NativeMatrix {
    fn shape(&self) -> [usize; 2] {
        [self.0.shape()[0], self.0.shape()[1]]
    }
    fn row(&self, index: usize) -> Result<Vec<f32>> {
        self.0.row(index)
    }
}

pub(super) fn load(file: Gguf, revision: String) -> Result<Model> {
    let (c, _) = layout(
        &file.metadata,
        file.tensors
            .iter()
            .map(|(name, t)| (name.as_str(), t.shape(), t.encoding())),
    )?;
    let tok = field(&file.metadata, "tnsr.tokenizer")?.as_bytes();
    ensure!(
        sha(tok) == field(&file.metadata, "tnsr.tokenizer_sha256")?,
        "native tokenizer checksum mismatch"
    );
    let (bytes, special) = native::convert(tok)?;
    let tokenizer = Tokenizer::from_bytes(bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    let eos = tokenizer
        .token_to_id(special["eos_token"].as_str().context("missing EOS")?)
        .context("invalid native EOS")?;
    ensure!(
        tokenizer.get_vocab_size(true) == c.vocab,
        "wrong native vocabulary"
    );
    let mut vectors = BTreeMap::new();
    let mut matrices = BTreeMap::new();
    for (name, t) in file.tensors {
        if t.shape().len() == 1 {
            vectors.insert(name, t.to_f32()?);
        } else {
            // Check values up front, including unused embedding rows. Both
            // packed formats store one little-endian FP16 scale at byte zero.
            let finite = match t.encoding() {
                Encoding::F32 => t
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|&w| f32::from_le_bytes(w).is_finite()),
                Encoding::Q4_0 | Encoding::Q8_0 => t
                    .data()
                    .chunks_exact(t.encoding().block().1)
                    .all(|b| half::f16::from_le_bytes([b[0], b[1]]).is_finite()),
                other => anyhow::bail!("{name}: unsupported native format {other:?}"),
            };
            ensure!(finite, "{name}: nonfinite native weight or scale");
            matrices.insert(name, Arc::new(NativeMatrix(t)) as Arc<dyn Matrix>);
        }
    }
    Ok(Model {
        decoder: Decoder::from_matrices_with_windows(
            c.base,
            c.kv_heads(),
            &c.windows()?,
            matrices,
            vectors,
        )?,
        #[cfg(feature = "cuda")]
        packed: None,
        tokenizer,
        template: String::new(),
        eos,
        revision,
    })
}

/// Produce a standalone inference artifact without modifying the checkpoint.
/// Reopen the staged file, check every row and bind a decoder before publishing.
pub fn quantize(args: &Quantize) -> Result<Value> {
    ensure!(
        args.max_rmse.is_none_or(|v| v.is_finite() && v >= 0.),
        "invalid RMSE limit"
    );
    let parent = args.to.parent().context("missing output parent")?;
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let parent = parent.canonicalize()?;
    ensure!(
        !parent.starts_with(args.source.canonicalize()?)
            && !parent.join("checkpoint.json").try_exists()?,
        "write inference files outside checkpoint directories"
    );
    ensure!(!args.to.try_exists()?, "output already exists");
    let (bundle, identity) = Bundle::open_with_identity(&args.source)?;
    drop(bundle.optimizer);
    ensure!(
        matches!(
            bundle.application.as_str(),
            "rust-lm" | "rust-grpo" | "rust-qat"
        ) && bundle.model.layout.aliases.is_empty(),
        "unsupported native model or aliases"
    );
    let policy = export_policy(args, &bundle.application, bundle.state.as_ref())?;
    let config_json = serde_json::to_string(&bundle.config)?;
    gguf_config(config_json.as_bytes())?;
    let path = if args.tokenizer.is_dir() {
        args.tokenizer.join("tokenizer.json")
    } else {
        args.tokenizer.clone()
    };
    let tok = fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    let hash = sha(tok.as_bytes());
    if let Some(state) = bundle.state {
        ensure!(
            state["tokenizer_sha256"] == hash,
            "native tokenizer checksum mismatch"
        );
    }
    // Keep uniform exports byte-compatible with v1. Readers of v2 must
    // validate both roles against the physical tensor descriptors.
    let mixed = policy.embedding != policy.matrices;
    let mut meta = Metadata::from([
        ("general.architecture".into(), "tnsr".into()),
        ("tnsr.version".into(), json!(if mixed { 2 } else { 1 })),
        ("tnsr.config".into(), config_json.into()),
        ("tnsr.format".into(), serde_json::to_value(policy.matrices)?),
        (
            "tnsr.source_model_sha256".into(),
            identity.model_sha256.clone().into(),
        ),
        ("tnsr.tokenizer_sha256".into(), hash.into()),
        ("tnsr.tokenizer".into(), tok.into()),
    ]);
    if mixed {
        meta.insert(
            "tnsr.embedding_format".into(),
            serde_json::to_value(policy.embedding)?,
        );
    }
    let tensors = &bundle.model.tensors;
    let mut staged = tempfile::NamedTempFile::new_in(&parent)?;
    let bytes = encode_with_policy(&meta, tensors, policy)?;
    let revision = sha(&bytes);
    let len = bytes.len();
    staged.write_all(&bytes)?;
    staged.as_file().sync_all()?;
    drop(bytes);
    let bytes = fs::read(staged.path())?;
    ensure!(revision == sha(&bytes), "staged GGUF hash mismatch");
    let file = Gguf::decode(bytes)?;
    let report = report::check(tensors, &file, policy, args.max_rmse)?;
    drop(bundle.model);
    load(file, revision.clone()).context("bind staged native GGUF")?;
    staged.persist_noclobber(&args.to)?;
    Ok(
        json!({"format":policy.matrices,"embedding_format":policy.embedding,"policy":policy,"source":identity,"file_bytes":len,"sha256":revision,"weights":report}),
    )
}
