//! Reproducible CPU comparison for precision and Adam state choices.
//! See docs/optimizer-quality.md for the workload and interpretation.
use anyhow::Result;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::HashMap;
use tnsr::{
    Executor, SimpleExecutor,
    compiler::fp8::{self, Role},
    fp8::Fp8Format,
    graph::{GradientOptions, TensorGraph},
    nn::RotaryDecoderConfig,
    optimizer::{Adam, AdamW8bit},
    tensor::{IndexTensor, TensorExpr, ValueDType},
    training::resident::AdamUpdate,
};
use tnsr_lm::Decoder;

const TOKENS: usize = 32;
const STEPS: usize = 32;
const LR: f32 = 0.001;
const CLIP: f32 = 1.;
type Row = [u32; TOKENS + 1];

// Even positions are independent random keys. Odd positions are predictable
// values. The held-out rows test the same mapping in different contexts.
fn row(rng: &mut StdRng) -> Row {
    let mut row = [0; TOKENS + 1];
    for pair in row.chunks_mut(2) {
        pair[0] = rng.random_range(0..16);
        if pair.len() == 2 {
            pair[1] = 16 + (7 * pair[0] + 3) % 16;
        }
    }
    row
}

#[derive(Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Compute {
    Bf16,
    Fp8,
    Fp8Delayed,
}

#[derive(Default, serde::Serialize)]
struct Counts {
    elements: usize,
    saturated: usize,
    rounded_to_zero: usize,
}

enum Moments {
    Dense(Adam),
    Packed(AdamW8bit),
}

impl Moments {
    fn step<G>(
        &mut self,
        graph: &TensorGraph<f32, G>,
        mut grads: HashMap<usize, Vec<f32>>,
    ) -> Result<AdamUpdate> {
        match self {
            Self::Packed(adam) => adam.step_clipped(graph, &grads, CLIP),
            Self::Dense(adam) => {
                // Match the packed implementation's ID order and norm precision.
                let mut ids: Vec<_> = grads.keys().copied().collect();
                ids.sort_unstable();
                let squared = ids
                    .iter()
                    .flat_map(|id| &grads[id])
                    .map(|&x| f64::from(x).powi(2))
                    .sum::<f64>();
                let update = AdamUpdate::new(adam.timestep(), squared as f32, CLIP)?;
                for g in grads.values_mut().flatten() {
                    *g *= update.gradient_scale;
                }
                adam.step(graph, &grads);
                Ok(update)
            }
        }
    }

    fn bytes(&self, model: &Decoder) -> usize {
        match self {
            Self::Packed(adam) => adam.storage_bytes(),
            Self::Dense(adam) => model
                .parameters()
                .iter()
                .map(|(_, named)| {
                    let (m, v) = adam.moments(named.parameter.id()).unwrap();
                    size_of_val(m) + size_of_val(v)
                })
                .sum(),
        }
    }
}

#[derive(serde::Serialize)]
struct Report {
    seed: u64,
    compute: Compute,
    e4m3: Counts,
    e5m2: Counts,
    moment_bits: u8,
    moment_bytes: usize,
    validation_initial: f64,
    validation_final: f64,
    max_grad_norm: f64,
    max_abs_weight: f32,
    clipped_steps: usize,
    train_losses: Vec<f32>,
}

fn train(
    seed: u64,
    compute: Compute,
    mut moments: Moments,
    training: &[Row],
    validation: &[Row],
) -> Result<Report> {
    let model = Decoder::new(
        RotaryDecoderConfig {
            vocab: 32,
            width: 64,
            hidden: 128,
            heads: 2,
            layers: 1,
            ..RotaryDecoderConfig::RUST_126M
        },
        seed,
    )?;
    let ids = |name| IndexTensor::input(name, vec![1, TOKENS]);
    let expr = model.weighted_loss(
        ids("tokens"),
        ids("targets"),
        TensorExpr::input("weights", vec![1, TOKENS]),
        ValueDType::BF16,
    )?;
    let mut eval = TensorGraph::new();
    let loss = eval.add_expr(&expr, false);
    let graph = eval.clone().with_gradients_with_options(
        loss,
        GradientOptions {
            compact_softmax: true,
        },
    );
    let mut scales = match compute {
        Compute::Bf16 => None,
        Compute::Fp8 => Some(fp8::ScaleState::dynamic()),
        Compute::Fp8Delayed => Some(fp8::ScaleState::delayed(4)?),
    };
    if scales.is_some() {
        let selected = fp8::plan(&graph)?;
        for role in [Role::Forward, Role::InputGradient, Role::WeightGradient] {
            assert!(selected.values().any(|op| op.role == role));
        }
    }
    let inputs = || HashMap::from([("weights".into(), vec![1. / TOKENS as f32; TOKENS])]);
    let indices = |row: &Row| {
        HashMap::from([
            ("tokens".into(), row[..TOKENS].to_vec()),
            ("targets".into(), row[1..].to_vec()),
        ])
    };
    // Evaluate all learned weights in one common precision. Validation rows
    // never run the differentiated graph or influence optimizer state.
    let score = || -> Result<f64> {
        let mut cpu = SimpleExecutor::new();
        let mut total = 0.;
        for row in validation {
            cpu.execute_with_indices(&eval, inputs(), indices(row))?;
            total += f64::from(cpu.get_value(loss).unwrap()[0]);
        }
        Ok(total / validation.len() as f64)
    };
    let mut report = Report {
        seed,
        compute,
        e4m3: Counts::default(),
        e5m2: Counts::default(),
        moment_bits: match moments {
            Moments::Dense(_) => 32,
            Moments::Packed(_) => 8,
        },
        validation_initial: score()?,
        validation_final: 0.,
        moment_bytes: 0,
        max_grad_norm: 0.,
        max_abs_weight: 0.,
        clipped_steps: 0,
        train_losses: vec![],
    };
    let mut cpu = SimpleExecutor::new();
    for (step, row) in training.iter().enumerate() {
        if let Some(scales) = &mut scales {
            let (_, metrics) =
                fp8::execute_with_scaling(&mut cpu, &graph, inputs(), indices(row), scales)?;
            for entry in metrics {
                let m = entry.metrics;
                let counts = match m.config.format() {
                    Fp8Format::E4M3 => &mut report.e4m3,
                    Fp8Format::E5M2 => &mut report.e5m2,
                };
                counts.elements += m.count;
                counts.saturated += m.saturated;
                counts.rounded_to_zero += m.rounded_to_zero;
            }
        } else {
            cpu.execute_with_indices(&graph, inputs(), indices(row))?;
        }
        let value = cpu.get_value(loss).unwrap()[0];
        assert!(value.is_finite());
        report.train_losses.push(value);
        let grads = cpu.get_gradients(&graph);
        for (name, p) in model.parameters().iter() {
            assert!(
                grads[&p.parameter.id()].iter().all(|x| x.is_finite()),
                "step {step}, {name}"
            );
        }
        let update = moments.step(&graph, grads)?;
        assert_eq!(update.timestep, step + 1);
        report.max_grad_norm = report.max_grad_norm.max(update.gradient_norm);
        report.clipped_steps += usize::from(update.gradient_scale < 1.);
        for (name, p) in model.parameters().iter() {
            for w in p.parameter.values()? {
                assert!(w.is_finite(), "step {step}, {name}");
                report.max_abs_weight = report.max_abs_weight.max(w.abs());
            }
        }
    }
    if scales.is_some() {
        assert!(report.e4m3.elements > 0 && report.e5m2.elements > 0);
    }
    report.moment_bytes = moments.bytes(&model);
    report.validation_final = score()?;
    assert!(report.validation_initial.is_finite() && report.validation_final.is_finite());
    println!("{}", serde_json::to_string(&report)?);
    assert!(report.validation_final < report.validation_initial);
    Ok(report)
}

#[test]
#[ignore = "multi-seed CPU convergence experiment"]
fn decoder_optimizer_quality() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(20261224);
    let training: [Row; STEPS] = std::array::from_fn(|_| row(&mut rng));
    let validation: [Row; 4] = std::array::from_fn(|_| row(&mut rng));
    assert!(validation.iter().all(|row| !training.contains(row)));
    for seed in [42, 123] {
        let mut initial = None;
        for compute in [Compute::Bf16, Compute::Fp8, Compute::Fp8Delayed] {
            let dense = train(
                seed,
                compute,
                Moments::Dense(Adam::new(LR)),
                &training,
                &validation,
            )?;
            let packed = train(
                seed,
                compute,
                Moments::Packed(AdamW8bit::new(LR)?),
                &training,
                &validation,
            )?;
            for report in [&dense, &packed] {
                assert_eq!(
                    *initial.get_or_insert(report.validation_initial.to_bits()),
                    report.validation_initial.to_bits()
                );
            }
            // The first update consumes full-precision moments in both arms.
            assert_eq!(dense.train_losses[..2], packed.train_losses[..2]);
            assert!(packed.moment_bytes < dense.moment_bytes / 3);
        }
    }
    Ok(())
}
