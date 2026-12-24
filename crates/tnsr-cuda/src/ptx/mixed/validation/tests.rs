use super::*;
use crate::tensor::{Parameter, TensorExpr};

#[test]
fn only_loss_ancestors_even_when_derivatives_are_interleaved() -> Result<()> {
    let input = TensorExpr::input("x", vec![3]);
    let p = Parameter::new(vec![1., 2., 3.], vec![3]);
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&(input * p.clone()).mean_all(), false);
    let unrelated = graph.add_expr(&TensorExpr::input("other", vec![1]), false);
    let graph = graph.with_gradients(output);
    let gradient = graph.gradient_metadata().param_to_grad[&p.id()];
    let mut plan = Plan::new(&graph, output, MixedOptions::default())?;
    let parent = graph.inputs(output)[0];
    // Exercise an interleaved lowering trace including an unrelated sink,
    // a multi-kernel operation and an alias with no materialization.
    for (node, start) in [
        (parent, 0),
        (gradient, 3),
        (parent, 4),
        (unrelated, 4),
        (output, 6),
    ] {
        if plan.switching(node) {
            plan.transition(start);
        }
    }
    plan.finish(7);
    assert_eq!(plan.ranges, [0..3, 6..7]);
    assert_eq!(plan.total(), 7);
    assert!(Plan::new(&graph, parent, MixedOptions::default()).is_err());
    assert!(Plan::new(&graph, NodeIndex::end(), MixedOptions::default()).is_err());
    let unsupported = MixedOptions {
        layer_norm_pair_fusion: true,
        ..Default::default()
    };
    assert!(Plan::new(&graph, output, unsupported).is_err());
    Ok(())
}
use crate::{
    graph::GradientOptions,
    nn::{RotaryDecoder, RotaryDecoderConfig},
    tensor::IndexTensor,
};

fn decoder() -> Result<(RotaryDecoder, TensorGraph<f32, WithGrad>, NodeIndex)> {
    let model = RotaryDecoder::new(
        RotaryDecoderConfig {
            width: 128,
            heads: 2,
            layers: 1,
            vocab: 128,
            hidden: 256,
            ..RotaryDecoderConfig::RUST_126M
        },
        42,
    )?;
    let indices = |name| IndexTensor::input(name, vec![2, 64]);
    let loss = model.weighted_loss(
        indices("tokens"),
        indices("targets"),
        TensorExpr::input("weights", vec![2, 64]),
        ValueDType::BF16,
    )?;
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&loss, false);
    let g = graph.with_gradients_with_options(
        output,
        GradientOptions {
            compact_softmax: true,
        },
    );
    Ok((model, g, output))
}

fn options() -> MixedOptions {
    MixedOptions {
        streaming_attention_layers: 1,
        swiglu_pair_fusion: true,
        incremental_allocation_reuse: true,
        direct_master_bindings: true,
        ..Default::default()
    }
}

#[test]
fn decoder_plan_contains_primal_inputs_and_skips_backward_emitters() -> Result<()> {
    let (_, g, output) = decoder()?;
    let mut plan = Plan::new(&g, output, options())?;
    let streaming = attention_training_online::streaming::Plan::new(&g, 1, &mut HashMap::new())?;
    let mut emit = [0_usize; 2];
    for region in swiglu_pair::recognize(&g)? {
        assert!(plan.needed.contains(&region.forward_emit));
        assert!(!plan.needed.contains(&region.backward_emit));
    }
    let order = g.toposort();
    for (step, &node) in order.iter().enumerate() {
        if plan.switching(node) {
            plan.transition(step);
        }
        if plan.selecting {
            assert!(!g.gradient_metadata().gradient_nodes.contains(&node));
            assert!(
                g.inputs(node)
                    .iter()
                    .all(|input| plan.needed.contains(input))
            );
        }
        if streaming.emits(node) {
            emit[usize::from(plan.selecting)] += 1;
        }
    }
    assert_eq!(emit, [1, 1]);
    let expected = order
        .iter()
        .copied()
        .filter(|n| plan.needed.contains(n))
        .collect::<Vec<_>>();
    plan.finish(order.len());
    let selected = plan
        .ranges
        .into_iter()
        .flat_map(|range| order[range].iter().copied())
        .collect::<Vec<_>>();
    assert_eq!(expected, selected);
    Ok(())
}

/// Includes direct master rotations, two graphs on a shared stream, and
/// agreement with the full BF16 pass across distinct labels and masks.
#[test]
#[ignore = "requires exclusive CUDA device for resident decoder replay"]
fn validation_history_matches_full_decoder_after_updates() -> Result<()> {
    use crate::ptx::resident::{AdamGroup, ResidentAdam};
    let (model, graph, output) = decoder()?;
    let owner = || {
        ResidentAdam::new_with_graph_replay(
            model
                .parameters()
                .iter()
                .map(|(_, p)| (p.parameter.clone(), 0))
                .collect(),
            vec![AdamGroup::new(1e-4)],
        )
    };
    let mut adam = owner()?;
    adam.begin_step()?;
    let compile =
        || adam.mixed_executor_with_validation(&graph, MatMulPrecision::Tf32x3, options(), output);
    let mut train = compile()?;
    let mut validation = compile()?;
    let count = validation
        .validation_kernel_count()
        .context("missing validation schedule")?;
    assert!(count > 0 && count < validation.info().kernels);
    assert!(train.scalar_history(0).is_err());
    let mut queue = train.scalar_history(2)?;
    assert!(queue.record(&train, output).is_err());
    let mut foreign = owner()?;
    foreign.begin_step()?;
    let other = foreign.mixed_executor_with_validation(
        &graph,
        MatMulPrecision::Tf32x3,
        options(),
        output,
    )?;
    assert!(queue.check(&other, output).is_err());
    let indices = |target| {
        HashMap::from([
            ("tokens".to_owned(), vec![1u32; 128]),
            ("targets".to_owned(), vec![target; 128]),
        ])
    };
    let mask = |scale: f32| HashMap::from([("weights".to_owned(), vec![scale / 128.; 128])]);
    for step in 0..2 {
        adam.begin_step()?;
        let labels = [2 + step, 11 + step];
        for (scale, target) in [1., 0.5].into_iter().zip(labels) {
            adam.validate_mixed(
                &mut validation,
                &graph,
                mask(scale),
                indices(target),
                output,
                &mut queue,
            )?;
            assert!(validation.read(output).is_err());
            assert!(queue.record(&validation, output).is_err());
        }
        let expected = queue.drain()?;
        assert_eq!(expected.len(), 2);
        assert!(queue.drain()?.is_empty());
        adam.begin_step()?;
        for (scale, target) in [1., 0.5].into_iter().zip(labels) {
            adam.accumulate_mixed(&mut train, &graph, mask(scale), indices(target))?;
            queue.record(&train, output)?;
        }
        assert!(queue.record(&train, output).is_err());
        let actual = queue.drain()?;
        assert!(actual.iter().all(|value| value.is_finite()));
        assert_eq!(actual[1], train.read(output)?[0]);
        assert_eq!(actual, expected);
        adam.step(1.)?;
    }
    Ok(())
}
