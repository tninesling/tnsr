//! Exercise the actual decoder, tied embedding, weighted loss, autograd and
//! activation checkpointing without opening a CUDA context.
use anyhow::Result;
use std::collections::HashMap;
use tnsr::{
    Executor, SimpleExecutor,
    compiler::fp8::{Role, execute_with_indices, plan},
    graph::{GradientOptions, TensorGraph},
    nn::RotaryDecoderConfig,
    tensor::{IndexTensor, TensorExpr, ValueDType},
};
use tnsr_lm::{Attention, Decoder, ModelConfig};

#[test]
fn fp8_decoder_training_preserves_checkpoint_gradients_and_learns() -> Result<()> {
    train_decoder(None)
}

#[test]
fn fp8_decoder_learns_with_packed_adam() -> Result<()> {
    train_decoder(Some(tnsr::optimizer::AdamW8bit::new(0.001)?))
}

fn train_decoder(mut adam: Option<tnsr::optimizer::AdamW8bit>) -> Result<()> {
    let model = Decoder::new(
        ModelConfig {
            base: RotaryDecoderConfig {
                vocab: 64,
                width: 64,
                hidden: 128,
                heads: 2,
                layers: 1,
                ..RotaryDecoderConfig::RUST_126M
            },
            attention: Attention::default(),
        },
        42,
    )?;
    let ids = |name| IndexTensor::input(name, vec![1, 32]);
    let expr = model.weighted_loss(
        ids("tokens"),
        ids("targets"),
        TensorExpr::input("weights", vec![1, 32]),
        ValueDType::BF16,
    )?;
    let mut graph = TensorGraph::new();
    let loss = graph.add_expr(&expr, false);
    let graph = graph.with_gradients_with_options(
        loss,
        GradientOptions {
            compact_softmax: true,
        },
    );
    let (checkpoint, stats) = model.checkpoint_ffn(graph.clone())?;
    assert!(stats.recomputed_nodes > 0);
    let selected = plan(&graph)?;
    for role in [Role::Forward, Role::InputGradient, Role::WeightGradient] {
        assert_eq!(selected.values().filter(|op| op.role == role).count(), 6);
    }
    let inputs = || HashMap::from([("weights".into(), vec![1. / 32.; 32])]);
    let indices = || {
        HashMap::from([
            ("tokens".into(), (0..32).map(|i| i % 8).collect()),
            ("targets".into(), (1..33).map(|i| i % 8).collect()),
        ])
    };
    let mut cpu = SimpleExecutor::new();
    cpu.execute_with_indices(&graph, inputs(), indices())?;
    let baseline = cpu.get_value(loss).unwrap()[0];
    let mut losses = vec![];
    for step in 0..4 {
        execute_with_indices(&mut cpu, &graph, inputs(), indices())?;
        let value = cpu.get_value(loss).unwrap()[0];
        let gradients = cpu.get_gradients(&graph);
        assert!(value.is_finite());
        losses.push(value);
        if step == 0 {
            assert!(
                (value - baseline).abs() < 0.05,
                "{value} vs BF16 {baseline}"
            );
            execute_with_indices(&mut cpu, &checkpoint, inputs(), indices())?;
            assert_eq!(cpu.get_value(loss).unwrap()[0].to_bits(), value.to_bits());
            assert_eq!(cpu.get_gradients(&checkpoint), gradients);
        }
        if let Some(adam) = &mut adam {
            adam.step_clipped(&graph, &gradients, 1.)?;
            assert_eq!(adam.timestep(), step + 1);
            let dense_bytes = gradients.values().map(|g| g.len() * 8).sum::<usize>();
            assert!(adam.storage_bytes() < dense_bytes / 3);
            continue;
        }
        for (name, named) in model.parameters().iter() {
            let parameter = &named.parameter;
            let grad = &gradients[&parameter.id()];
            let mut master = parameter.values()?;
            assert_eq!(grad.len(), master.len());
            assert!(grad.iter().all(|x| x.is_finite()), "{name}");
            for (x, &g) in master.iter_mut().zip(grad) {
                *x -= 0.01 * g;
            }
            parameter.set_values(master)?;
        }
    }
    let optimizer = if adam.is_some() { "8-bit Adam" } else { "SGD" };
    eprintln!("{optimizer} decoder initial BF16 loss={baseline:.6}, FP8 losses={losses:?}");
    assert!(losses[3] < losses[0]);
    Ok(())
}
