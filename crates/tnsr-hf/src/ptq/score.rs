//! Teacher-forced evaluation of the serialized model with optional parity
//! against the training graph evaluated at the same master weights.
use super::*;
use std::{collections::HashMap, path::PathBuf};
use tnsr_core::{
    Executor, SimpleExecutor,
    tensor::{IndexTensor, ValueDType},
};

#[derive(clap::Args)]
pub struct Score {
    /// Native GGUF inference file.
    pub model: PathBuf,
    /// JSON array of token-ID rows. Each row starts with an empty cache.
    #[arg(long)]
    pub data: PathBuf,
    /// Also simulate this export policy on the source Safetensors bundle.
    #[arg(long)]
    pub check_against: Option<PathBuf>,
    /// Fail if any logit differs from the simulated weight graph by more than this.
    #[arg(long, requires = "check_against")]
    pub max_logit_error: Option<f64>,
}

fn reference(path: &Path, file: &Gguf, config: ModelConfig) -> Result<tnsr_lm::Decoder> {
    let (bundle, identity) = Bundle::open_with_identity(path)?;
    drop(bundle.optimizer);
    ensure!(
        identity.model_sha256 == field(&file.metadata, "tnsr.source_model_sha256")?
            && bundle.config
                == tnsr_io::parse_json(field(&file.metadata, "tnsr.config")?.as_bytes())?,
        "reference weights or architecture differ from the export source"
    );
    if let Some(state) = bundle.state {
        ensure!(
            state["tokenizer_sha256"] == field(&file.metadata, "tnsr.tokenizer_sha256")?,
            "reference tokenizer mismatch"
        );
    }
    tnsr_lm::Decoder::from_parameters(config, bundle.model.load_weights()?)
}

/// Score all next-token targets, weighting each token equally across rows.
/// Logit error compares two executions of the same rounding policy.
pub fn score(args: &Score) -> Result<Value> {
    ensure!(
        args.max_logit_error
            .is_none_or(|v| args.check_against.is_some() && v.is_finite() && v >= 0.),
        "a logit error limit needs a reference and a nonnegative finite tolerance"
    );
    let data = fs::read(&args.data).context("read evaluation rows")?;
    let rows: Vec<Vec<u32>> = serde_json::from_slice(&data)?;
    ensure!(!rows.is_empty(), "empty evaluation data");
    let bytes = fs::read(&args.model)?;
    let revision = sha(&bytes);
    let file = Gguf::decode(bytes)?;
    ensure!(is_native(&file.metadata), "expected a native GGUF");
    let (config, policy) = layout(
        &file.metadata,
        file.tensors
            .iter()
            .map(|(name, t)| (name.as_str(), t.shape(), t.encoding())),
    )?;
    let vocab = u32::try_from(config.vocab)?;
    for (i, row) in rows.iter().enumerate() {
        ensure!(
            row.len() >= 2
                && row.len() - 1 <= config.max_sequence
                && row.iter().all(|&id| id < vocab),
            "invalid evaluation row {i}"
        );
    }
    let reference = args
        .check_against
        .as_ref()
        .map(|p| reference(p, &file, config))
        .transpose()?;
    let mut session = load(file, revision.clone())?.session();
    let mut cpu = SimpleExecutor::new();
    let mut targets = 0usize;
    let mut nll = 0.;
    let mut row_loss_nats = Vec::with_capacity(rows.len());
    let mut squared = 0.;
    let mut peak = 0_f64;
    for row in &rows {
        session.reset();
        let steps = row.len() - 1;
        let expected = if let Some(model) = &reference {
            let input = IndexTensor::constant(row[..steps].to_vec(), vec![1, steps])?;
            let expr = model.qat_forward(input, ValueDType::F32, policy)?;
            let all = cpu.execute(&expr.into(), HashMap::new())?;
            ensure!(
                Some(all.len()) == steps.checked_mul(config.vocab)
                    && all.iter().all(|x| x.is_finite()),
                "invalid reference logits"
            );
            Some(all)
        } else {
            None
        };
        let mut row_nll = 0.;
        for (i, pair) in row.windows(2).enumerate() {
            let scores = session.append(&pair[..1])?;
            ensure!(
                scores.len() == config.vocab && scores.iter().all(|v| v.is_finite()),
                "invalid native logits"
            );
            let max = f64::from(scores.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let z = scores
                .iter()
                .map(|&v| (f64::from(v) - max).exp())
                .sum::<f64>();
            let loss = (max - f64::from(scores[usize::try_from(pair[1])?])) + z.ln();
            nll += loss;
            row_nll += loss;
            targets += 1;
            if let Some(all) = &expected {
                let start = i * config.vocab;
                for (&a, &b) in all[start..start + config.vocab].iter().zip(&scores) {
                    let d = f64::from(a) - f64::from(b);
                    peak = peak.max(d.abs());
                    squared += d * d;
                }
            }
        }
        row_loss_nats.push(row_nll / steps as f64);
    }
    let loss = nll / targets as f64;
    let perplexity = loss.exp();
    ensure!(perplexity.is_finite(), "perplexity overflow");
    if let Some(max) = args.max_logit_error {
        ensure!(peak <= max, "maximum logit error {peak} exceeds {max}");
    }
    let parity = reference.map(|_| {
        json!({"max_abs":peak,
        "rmse":(squared / targets as f64 / config.vocab as f64).sqrt()})
    });
    Ok(
        json!({"revision":revision,"data_sha256":sha(&data),"policy":policy,
        "rows":rows.len(),"targets":targets,"loss_nats":loss,"perplexity":perplexity,
        "row_loss_nats":row_loss_nats,"logit_error":parity}),
    )
}
