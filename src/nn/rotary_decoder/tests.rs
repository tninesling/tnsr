use super::*;
use crate::{
    Executor, SimpleExecutor,
    graph::{GradientOptions, TensorGraph},
};
use std::collections::HashMap;

const TINY: RotaryDecoderConfig = RotaryDecoderConfig {
    vocab: 11,
    width: 8,
    hidden: 16,
    layers: 2,
    heads: 2,
    max_sequence: 4,
    ..RotaryDecoderConfig::RUST_126M
};

fn run(expr: Tensor) -> Vec<f32> {
    SimpleExecutor::new()
        .execute(&expr.into(), HashMap::new())
        .unwrap()
}

#[test]
fn normalization_and_rotation() -> Result<()> {
    let x = Tensor::constant(vec![3., 4., 0., 0.], vec![2, 2]);
    let scale = Tensor::constant(vec![2., 1.], vec![2]);
    let y = run(rms_norm(x, scale, 0.5)?);
    assert!((y[0] - 6. / 13f32.sqrt()).abs() < 1e-6);
    assert!((y[1] - 4. / 13f32.sqrt()).abs() < 1e-6);
    assert_eq!(y[2..], [0., 0.]);
    let rope = RotaryEmbedding::new(1, 4, 1, 10_000.)?;
    let y = run(rope.apply(Tensor::constant(vec![1., 0., 0., 1.], vec![1, 1, 1, 4]))?);
    let expected = [1f32.cos(), -0.01f32.sin(), 1f32.sin(), 0.01f32.cos()];
    for (a, b) in y.iter().zip(expected) {
        assert!((a - b).abs() < 1e-6);
    }
    assert!(RotaryEmbedding::new(1, 3, 0, 1e4).is_err());
    Ok(())
}

#[test]
fn shape_and_parameter_contract() -> Result<()> {
    assert_eq!(
        RotaryDecoderConfig::RUST_126M.parameter_count()?,
        125_854_464
    );
    assert!(
        RotaryDecoderConfig { width: 6, ..TINY }
            .parameter_count()
            .is_err()
    );
    let model = RotaryDecoder::new(TINY, 42)?;
    let count: usize = model
        .parameters()
        .iter()
        .map(|(_, p)| p.parameter.shape().iter().product::<usize>())
        .sum();
    assert_eq!(TINY.parameter_count()?, count);
    assert_eq!(model.parameters().iter().count(), 2 + 7 * TINY.layers);
    let restored = RotaryDecoder::from_parameters(model.config(), model.parameters().clone())?;
    for (name, entry) in model.parameters().iter() {
        let rebound = restored.parameters().get(name, entry.parameter.shape())?;
        assert_eq!(entry.parameter.id(), rebound.id());
    }
    let wrong_vocab = RotaryDecoderConfig { vocab: 12, ..TINY };
    assert!(RotaryDecoder::from_parameters(wrong_vocab, model.parameters().clone()).is_err());
    assert!(RotaryDecoder::from_parameters(TINY, NamedParameters::default()).is_err());
    for shape in [vec![1, 0], vec![2], vec![1, 5], vec![usize::MAX, 2]] {
        assert!(
            model
                .forward(IndexTensor::input("tokens", shape), ValueDType::F32)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn future_tokens_and_other_batch_rows_cannot_change_prefix() -> Result<()> {
    let model = RotaryDecoder::new(TINY, 42)?;
    let logits = |ids| -> Result<_> {
        Ok(run(model.forward(
            IndexTensor::constant(ids, vec![2, 3])?,
            ValueDType::F32,
        )?))
    };
    let a = logits(vec![1, 2, 3, 4, 5, 6])?;
    let b = logits(vec![1, 2, 7, 8, 9, 10])?;
    assert_eq!(a.len(), 6 * TINY.vocab);
    assert_eq!(a[..2 * TINY.vocab], b[..2 * TINY.vocab]);
    assert_ne!(
        a[2 * TINY.vocab..3 * TINY.vocab],
        b[2 * TINY.vocab..3 * TINY.vocab]
    );
    Ok(())
}

#[test]
fn gradients_reach_all_weights_and_match_finite_differences() -> Result<()> {
    let model = RotaryDecoder::new(TINY, 42)?;
    let ids = |v| IndexTensor::constant(v, vec![1, 4]);
    let loss = model.loss(
        ids(vec![1, 2, 1, 5])?,
        ids(vec![2, 1, 5, 3])?,
        ValueDType::F32,
    )?;
    let mut graph = TensorGraph::new();
    let out = graph.add_expr(&loss, false);
    let graph = graph.with_gradients_with_options(
        out,
        GradientOptions {
            compact_softmax: true,
        },
    );
    let mut cpu = SimpleExecutor::new();
    cpu.execute(&graph, HashMap::new())?;
    let gradients = cpu.get_gradients(&graph);
    for (name, entry) in model.parameters().iter() {
        let p = &entry.parameter;
        let grad = &gradients[&p.id()];
        assert!(
            grad.iter().all(|g| g.is_finite()) && grad.iter().any(|g| *g != 0.),
            "{name}"
        );
        let mut values = p.values()?;
        // Repeated token 1 exercises both lookup and output contributions.
        let i = if name == "token.weight" {
            TINY.width
        } else {
            0
        };
        let initial = values[i];
        let delta = 1e-3;
        let mut sample = |dx| -> Result<f32> {
            values[i] = initial + dx;
            p.set_values(values.clone())?;
            Ok(run(loss.clone())[0])
        };
        let numeric = (sample(delta)? - sample(-delta)?) / (2. * delta);
        values[i] = initial;
        p.set_values(values)?;
        assert!(
            (numeric - grad[i]).abs() < 2e-3 + 0.01 * numeric.abs(),
            "{name} {numeric} vs {}",
            grad[i]
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn mixed_decoder_matches_cpu_loss_and_gradients() -> Result<()> {
    use crate::ptx::{
        mixed::MixedOptions,
        resident::{AdamGroup, ResidentAdam},
    };
    use crate::tile::MatMulPrecision;
    let model = RotaryDecoder::new(TINY, 42)?;
    let mut owner = match ResidentAdam::new_adamw_with_graph_replay(
        model
            .parameters()
            .iter()
            .map(|(_, entry)| (entry.parameter.clone(), 0))
            .collect(),
        vec![AdamGroup::new(1e-4)],
    ) {
        Err(e)
            if std::env::var("TNSR_REQUIRE_CUDA").as_deref() != Ok("1")
                && e.to_string()
                    .starts_with("initialize resident training CUDA device") =>
        {
            return Ok(());
        }
        result => result?,
    };
    let loss = model.loss(
        IndexTensor::input("x", vec![1, 4]),
        IndexTensor::input("y", vec![1, 4]),
        ValueDType::BF16,
    )?;
    let mut graph = TensorGraph::new();
    let out = graph.add_expr(&loss, false);
    let graph = graph.with_gradients_with_options(
        out,
        GradientOptions {
            compact_softmax: true,
        },
    );
    let ids = HashMap::from([
        ("x".into(), vec![1, 2, 1, 5]),
        ("y".into(), vec![2, 1, 5, 3]),
    ]);
    let mut cpu = SimpleExecutor::new();
    cpu.execute_with_indices(&graph, HashMap::new(), ids.clone())?;
    let expected = cpu.get_gradients(&graph);
    owner.begin_step()?;
    let mut gpu = owner.mixed_executor_with_options(
        &graph,
        MatMulPrecision::Tf32x3,
        MixedOptions {
            incremental_allocation_reuse: true,
            direct_master_bindings: true,
            ..Default::default()
        },
    )?;
    owner.accumulate_mixed(&mut gpu, &graph, HashMap::new(), ids)?;
    let actual_loss = gpu.read(out)?[0];
    let expected_loss = cpu.get_value(out).unwrap()[0];
    assert!(
        (actual_loss - expected_loss).abs() < 0.01,
        "{actual_loss} vs {expected_loss}"
    );
    owner.step(0.)?;
    let actual = owner.gradients()?;
    for (name, p) in model.parameters().iter() {
        let id = p.parameter.id();
        assert_eq!(actual[&id].len(), expected[&id].len());
        for (&a, &b) in actual[&id].iter().zip(&expected[&id]) {
            assert!((a - b).abs() < 0.002 + 0.03 * b.abs(), "{name} {a} vs {b}");
        }
    }
    Ok(())
}
