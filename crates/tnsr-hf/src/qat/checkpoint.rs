//! rust-qat v1 persists the FP32 master parameters and Adam state. Packed
//! weights are inference exports and never stand in for a trainable master.
use super::{Args, Optimizer, Precision, WeightFormat};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tnsr_core::quantization::{QatSchedule, WeightPolicy};
use tnsr_io::{Bundle, Identity, Snapshot, TensorView};
use tnsr_lm::Decoder;
use tnsr_training::{Adam, AdamW8bit};

const PACKED: &str = "adam_block256_i8_u8_v1";

const APPLICATION: &str = "rust-qat";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    version: u32,
    source: Identity,
    pub tokenizer_sha256: String,
    pub data_sha256: String,
    pub step: usize,
    pub qat: QatSchedule,
    pub settings: Settings,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    backend: String,
    optimizer: String,
    lr: f32,
    #[serde(default)]
    pub precision: Precision,
}

fn destination(path: &Path, source: &Path) -> Result<()> {
    ensure!(!path.try_exists()?, "QAT output already exists");
    // Creating a subdirectory inside a bundle would invalidate its file list.
    let absolute = std::env::current_dir()?.join(path);
    for parent in absolute.ancestors().skip(1) {
        if parent.try_exists()? {
            let parent = parent.canonicalize()?;
            ensure!(
                !parent.starts_with(source.canonicalize()?)
                    && !parent.join("checkpoint.json").try_exists()?,
                "QAT output must be outside existing checkpoints"
            );
            return Ok(());
        }
        ensure!(parent.file_name().is_some(), "invalid QAT output path");
    }
    anyhow::bail!("missing checkpoint parent")
}

pub(super) fn load(args: &Args, data_hash: &str) -> Result<(Decoder, State, Optimizer)> {
    let (bundle, state) = match (&args.init_from, &args.resume) {
        (Some(path), None) => {
            destination(&args.output, path)?;
            let (mut bundle, source) = Bundle::open_with_identity(path)?;
            ensure!(
                matches!(bundle.application.as_str(), "rust-lm" | "rust-grpo"),
                "expected a rust-lm or rust-grpo initialization"
            );
            bundle.optimizer = None;
            let metadata = bundle.state.take().context("missing source state")?;
            let state = State {
                version: 1,
                source,
                tokenizer_sha256: metadata["tokenizer_sha256"]
                    .as_str()
                    .context("missing tokenizer digest")?
                    .into(),
                data_sha256: data_hash.into(),
                step: 0,
                qat: QatSchedule {
                    policy: WeightPolicy {
                        matrices: args.matrices.unwrap_or(WeightFormat::Q4_0),
                        embedding: args.embedding.unwrap_or(WeightFormat::Q8_0),
                    },
                    start_step: args.start_step.unwrap_or(0),
                },
                settings: Settings {
                    backend: "cpu".into(),
                    optimizer: if args.packed_moments { PACKED } else { "adam" }.into(),
                    lr: args.lr.unwrap_or(1e-4),
                    precision: args.precision.unwrap_or_default(),
                },
            };
            (bundle, state)
        }
        (None, Some(path)) => {
            destination(&args.output, path)?;
            let mut bundle = Bundle::resume(path, APPLICATION)?;
            let state: State =
                serde_json::from_value(bundle.state.take().context("missing QAT state")?)?;
            ensure!(state.step > 0, "invalid QAT resume step");
            ensure!(state.data_sha256 == data_hash, "QAT training data changed");
            ensure!(
                (!args.packed_moments || state.settings.optimizer == PACKED)
                    && args.lr.is_none_or(|lr| lr == state.settings.lr)
                    && args.precision.is_none_or(|p| p == state.settings.precision)
                    && args
                        .start_step
                        .is_none_or(|step| step == state.qat.start_step)
                    && args.matrices.is_none_or(|m| m == state.qat.policy.matrices)
                    && args
                        .embedding
                        .is_none_or(|e| e == state.qat.policy.embedding),
                "QAT resume settings or policy mismatch"
            );
            (bundle, state)
        }
        _ => anyhow::bail!("specify exactly one of --init-from or --resume"),
    };
    ensure!(
        state.version == 1
            && state.settings.backend == "cpu"
            && matches!(state.settings.optimizer.as_str(), "adam" | PACKED)
            && state.settings.lr.is_finite()
            && state.settings.lr > 0.
            && i32::try_from(state.qat.start_step).is_ok(),
        "invalid QAT version, optimizer, learning rate or start step"
    );
    for digest in [
        &state.tokenizer_sha256,
        &state.source.model_sha256,
        &state.source.descriptor_sha256,
    ] {
        ensure!(
            digest.len() == 64 && digest.bytes().all(|c| c.is_ascii_hexdigit()),
            "invalid QAT provenance digest"
        );
    }
    ensure!(
        bundle.model.layout.aliases.is_empty()
            && bundle.model.layout.groups.values().all(|g| g == "train"),
        "unexpected native decoder aliases or groups"
    );
    let config = crate::ptq::config(&serde_json::to_vec(&bundle.config)?)?;
    let model = Decoder::from_parameters(config, bundle.model.load_weights()?)?;
    drop(bundle.model);
    let policy = state.qat.policy;
    ensure!(
        policy == WeightPolicy::F32
            || model.parameters().iter().any(|(name, entry)| {
                policy.for_tensor(name, entry.parameter.shape()) != WeightFormat::F32
            }),
        "no matrices eligible for the requested QAT policy"
    );
    if state.settings.optimizer == PACKED {
        let mut adam = AdamW8bit::new(state.settings.lr)?;
        if let Some(archive) = bundle.optimizer {
            let mut map = tnsr_io::packed::restore(model.parameters(), &archive, |_| false)?;
            let entries = model
                .parameters()
                .iter()
                .map(|(name, entry)| {
                    let p = &entry.parameter;
                    Ok((
                        p,
                        map.remove(&p.id())
                            .with_context(|| format!("missing packed Adam state for {name}"))?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            adam.restore_moments(state.step, entries)?;
        }
        return Ok((model, state, Optimizer::Packed(adam)));
    }
    let mut adam = Adam::new(state.settings.lr);
    if let Some(archive) = bundle.optimizer {
        ensure!(
            archive.layout.aliases.is_empty()
                && archive.tensors.len() == 2 * model.parameters().iter().count(),
            "incompatible QAT optimizer archive"
        );
        let mut moments = Vec::new();
        for (name, entry) in model.parameters().iter() {
            let p = &entry.parameter;
            let read = |prefix| {
                let key = format!("{prefix}.{name}");
                let tensor = archive
                    .tensors
                    .get(&key)
                    .with_context(|| format!("missing {key}"))?;
                ensure!(
                    tensor.shape() == p.shape()
                        && archive.layout.groups.get(&key) == Some(&entry.group),
                    "wrong QAT moment shape or group for {key}"
                );
                tensor.to_f32()
            };
            moments.push((p, read("first")?, read("second")?));
        }
        adam.restore_moments(state.step, moments)?;
    }
    Ok((model, state, Optimizer::Dense(adam)))
}

fn dense_snapshot(model: &Decoder, adam: &Adam) -> Result<Snapshot> {
    let mut archive = Snapshot {
        tensors: Default::default(),
        layout: Default::default(),
    };
    for (name, entry) in model.parameters().iter() {
        let p = &entry.parameter;
        let (first, second) = adam
            .moments(p.id())
            .with_context(|| format!("missing Adam state for {name}"))?;
        for (prefix, values) in [("first", first), ("second", second)] {
            let key = format!("{prefix}.{name}");
            let tensor = TensorView::from_f32(p.shape().clone(), values)?;
            archive
                .layout
                .groups
                .insert(key.clone(), entry.group.clone());
            archive.tensors.insert(key, tensor);
        }
    }
    Ok(archive)
}

pub(super) fn save(
    path: &Path,
    model: &Decoder,
    adam: Optimizer,
    state: &State,
) -> Result<Identity> {
    let archive = match adam {
        Optimizer::Dense(a) => dense_snapshot(model, &a)?,
        Optimizer::Packed(a) => {
            tnsr_io::packed::snapshot(model.parameters(), a.into_moments(), |_| false)?
        }
    };
    Bundle {
        application: APPLICATION.into(),
        config: serde_json::to_value(model.config())?,
        model: Snapshot::capture(model.parameters())?,
        optimizer: Some(archive),
        state: Some(serde_json::to_value(state)?),
    }
    .publish_with_identity(path)
}
