//! CPU reference fine-tuning with simulated block quantization. Input is a
//! JSON array of equal-length token-ID rows, e.g. [[1,2,3], [4,5,6]]. Each
//! update predicts the following token at every position of a single row.
//! Rows cycle in file order, so the Adam step also determines the next row.
mod checkpoint;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::HashMap, fs, path::PathBuf};
use tnsr_core::{
    Executor, SimpleExecutor,
    graph::{GradientOptions, TensorGraph},
    quantization::WeightFormat,
    tensor::{IndexTensor, TensorExpr, ValueDType},
};
use tnsr_training::{Adam, AdamW8bit};

enum Optimizer {
    Dense(Adam),
    Packed(AdamW8bit),
}

impl Optimizer {
    fn timestep(&self) -> usize {
        match self {
            Self::Dense(a) => a.timestep(),
            Self::Packed(a) => a.timestep(),
        }
    }

    fn step<G>(
        &mut self,
        graph: &TensorGraph<f32, G>,
        gradients: &HashMap<usize, Vec<f32>>,
    ) -> Result<()> {
        match self {
            Self::Dense(a) => a.step(graph, gradients),
            Self::Packed(a) => {
                a.step(graph, gradients)?;
            }
        }
        Ok(())
    }
}

/// CPU compute rounding is independent of the deployment weight encoding.
#[derive(
    Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    #[default]
    F32,
    Bf16,
}

#[derive(Clone, clap::Args)]
pub struct Args {
    /// Start fresh Adam state from verified rust-lm or rust-grpo weights.
    #[arg(long, required_unless_present = "resume", conflicts_with = "resume")]
    pub init_from: Option<PathBuf>,
    /// Continue a rust-qat checkpoint. Omitted options inherit saved settings.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// JSON array of equal-length token-ID rows (at least two IDs per row).
    #[arg(long)]
    pub data: PathBuf,
    /// New checkpoint directory outside any existing bundle.
    #[arg(long)]
    pub output: PathBuf,
    /// Additional Adam updates, cycling through rows in file order.
    #[arg(long, default_value_t = 1)]
    pub steps: usize,
    /// Adam learning rate (initial default 0.0001).
    #[arg(long)]
    pub lr: Option<f32>,
    /// Store Adam moments in 8-bit blocks. Resume inherits the saved encoding.
    #[arg(long)]
    pub packed_moments: bool,
    /// Compute rounding (initial default f32). Update math and master weights stay FP32.
    #[arg(long, value_enum)]
    pub precision: Option<Precision>,
    /// Aligned projection rows (f32, q4_0 [default], q8_0).
    #[arg(long)]
    pub matrices: Option<WeightFormat>,
    /// Tied embedding and output projection (f32, q4_0, q8_0 [default]).
    #[arg(long)]
    pub embedding: Option<WeightFormat>,
    /// Number of initial updates with dense weights before simulated rounding (default 0).
    #[arg(long)]
    pub start_step: Option<usize>,
}

pub fn run(args: &Args) -> Result<Value> {
    ensure!(args.steps > 0, "expected a positive number of updates");
    let bytes = fs::read(&args.data).context("read QAT training rows")?;
    let rows: Vec<Vec<u32>> = serde_json::from_slice(&bytes).context("decode token ID rows")?;
    let (model, mut state, mut adam) = checkpoint::load(args, &super::sha(&bytes))?;
    let config = model.config();
    let length = rows.first().context("empty QAT dataset")?.len();
    ensure!(
        length >= 2 && length - 1 <= config.max_sequence,
        "each QAT row needs 2 or more IDs within the model context"
    );
    let vocab = u32::try_from(config.vocab)?;
    for (i, row) in rows.iter().enumerate() {
        ensure!(
            row.len() == length && row.iter().all(|&id| id < vocab),
            "wrong length or out-of-vocabulary ID in QAT row {i}"
        );
    }
    let end = state
        .step
        .checked_add(args.steps)
        .context("QAT step overflow")?;
    ensure!(i32::try_from(end).is_ok(), "Adam step overflow");
    let precision = match state.settings.precision {
        Precision::F32 => ValueDType::F32,
        Precision::Bf16 => ValueDType::BF16,
    };
    let metrics = train(&model, &mut adam, &rows, end, state.qat, precision)?;
    state.step = adam.timestep();
    let identity = checkpoint::save(&args.output, &model, adam, &state)?;
    Ok(json!({
        "step": state.step, "qat": state.qat, "settings": state.settings,
        "data_sha256": state.data_sha256, "tokenizer_sha256": state.tokenizer_sha256,
        "metrics": metrics, "identity": identity
    }))
}

fn train(
    model: &tnsr_lm::Decoder,
    adam: &mut Optimizer,
    rows: &[Vec<u32>],
    end: usize,
    schedule: tnsr_core::quantization::QatSchedule,
    precision: ValueDType,
) -> Result<Vec<Value>> {
    let sequence = rows[0].len() - 1;
    let mut metrics = Vec::new();
    // FakeQuantize reads current master values on every execution. Only the
    // delayed-start policy transition requires a new differentiated graph.
    while adam.timestep() < end {
        let policy = schedule.at(adam.timestep());
        let input = |name| IndexTensor::input(name, vec![1, sequence]);
        let loss = model.qat_weighted_loss(
            input("tokens"),
            input("targets"),
            TensorExpr::input("weights", vec![1, sequence]),
            precision,
            policy,
        )?;
        let mut graph = TensorGraph::new();
        let root = graph.add_expr(&loss, false);
        let graph = graph.with_gradients_with_options(
            root,
            GradientOptions {
                compact_softmax: true,
            },
        );
        let mut cpu = SimpleExecutor::new();
        while adam.timestep() < end && schedule.at(adam.timestep()) == policy {
            let index = adam.timestep() % rows.len();
            let row = &rows[index];
            cpu.execute_with_indices(
                &graph,
                HashMap::from([("weights".into(), vec![1. / sequence as f32; sequence])]),
                HashMap::from([
                    ("tokens".into(), row[..sequence].to_vec()),
                    ("targets".into(), row[1..].to_vec()),
                ]),
            )?;
            let loss = cpu.get_value(root).context("missing QAT loss")?[0];
            let gradients = cpu.get_gradients(&graph);
            // Accumulate in durable tensor-name order, independent of fresh IDs.
            let mut squared = 0.;
            for (name, entry) in model.parameters().iter() {
                let p = &entry.parameter;
                let g = gradients
                    .get(&p.id())
                    .with_context(|| format!("missing gradient for {name}"))?;
                ensure!(
                    g.len() == p.shape().iter().product::<usize>(),
                    "wrong gradient length for {name}"
                );
                squared += g.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
            }
            ensure!(
                loss.is_finite() && squared.is_finite(),
                "nonfinite QAT loss or gradient"
            );
            adam.step(&graph, &gradients)?;
            metrics.push(json!({
                "step": adam.timestep(), "row": index, "policy": policy,
                "loss": loss, "gradient_norm": squared.sqrt(),
            }));
        }
    }
    Ok(metrics)
}
