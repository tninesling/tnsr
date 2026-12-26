//! Compare the tied, masked vocabulary projection with and without logit replay.
#![cfg(feature = "cuda")]

use anyhow::{Result, ensure};
use std::collections::HashMap;
use tnsr::{
    graph::{GradientOptions, TensorGraph},
    nn::RotaryDecoderConfig,
    ptx::{
        mixed::MixedOptions,
        resident::{AdamGroup, ResidentAdam},
    },
    tensor::{IndexTensor, TensorExpr, ValueDType},
    tile::MatMulPrecision,
};
use tnsr_lm::{ActivationPolicy, Decoder};

#[test]
#[ignore = "requires an exclusive CUDA turn"]
fn chunked_projection_matches_dense_cuda_loss_and_raw_gradients() -> Result<()> {
    let model = Decoder::new(
        RotaryDecoderConfig {
            layers: 1,
            width: 64,
            heads: 1,
            hidden: 128,
            vocab: 512,
            max_sequence: 128,
            layer_loop: None,
            ..RotaryDecoderConfig::RUST_126M
        },
        42,
    )?;
    let ids = (0..=128u32).map(|i| (i * 7 + 3) % 37).collect::<Vec<_>>();
    let run = |chunked: Option<ActivationPolicy>| -> Result<_> {
        let tokens = IndexTensor::input("tokens", vec![1, 128]);
        let weights = TensorExpr::input("weights", vec![1, 128]);
        let mut indices = HashMap::from([("tokens".into(), ids[..128].to_vec())]);
        let loss = if chunked.is_some() {
            let targets = ids[1..]
                .chunks(48)
                .zip(["first", "second", "tail"])
                .map(|(rows, name)| {
                    indices.insert(name.into(), rows.to_vec());
                    IndexTensor::input(name, vec![rows.len()])
                })
                .collect::<Vec<_>>();
            model.chunked_weighted_loss(tokens, &targets, weights, ValueDType::BF16)?
        } else {
            indices.insert("targets".into(), ids[1..].to_vec());
            model.weighted_loss(
                tokens,
                IndexTensor::input("targets", vec![1, 128]),
                weights,
                ValueDType::BF16,
            )?
        };
        let mut graph = TensorGraph::new();
        let out = graph.add_expr(&loss, false);
        let mut graph = graph.with_gradients_with_options(
            out,
            GradientOptions {
                compact_softmax: true,
            },
        );
        if let Some(policy) = chunked {
            graph = policy.apply_with_logits(&model, graph, true)?.0;
        }
        let mut owner = ResidentAdam::new_adamw_with_graph_replay(
            model
                .parameters()
                .iter()
                .map(|(_, p)| (p.parameter.clone(), 0))
                .collect(),
            vec![AdamGroup::new(0.)],
        )?;
        owner.begin_step()?;
        let mut exec = owner.mixed_executor_with_options(
            &graph,
            MatMulPrecision::Tf32x3,
            MixedOptions {
                streaming_attention_layers: 1,
                swiglu_pair_fusion: true,
                incremental_allocation_reuse: true,
                direct_master_bindings: true,
                ..Default::default()
            },
        )?;
        let mask = (0..128)
            .map(|i| if i % 4 == 0 { 0. } else { 1. / 96. })
            .collect();
        owner.accumulate_mixed(
            &mut exec,
            &graph,
            HashMap::from([("weights".into(), mask)]),
            indices,
        )?;
        let value = exec.read(out)?[0];
        let step = owner.step(0.)?;
        ensure!(
            step.gradient_scale == 1. && step.gradient_norm > 0.,
            "invalid gradient sample"
        );
        Ok((value, owner.gradients()?))
    };
    let (loss, reference) = run(None)?;
    let every = std::num::NonZeroUsize::new(1);
    for (checkpoint_blocks, replay_attention) in [(None, false), (every, false), (every, true)] {
        let (actual, grads) = run(Some(ActivationPolicy {
            checkpoint_blocks,
            replay_attention,
            ..Default::default()
        }))?;
        assert!((loss - actual).abs() < 1e-5, "loss {loss} vs {actual}");
        for (name, entry) in model.parameters().iter() {
            let id = entry.parameter.id();
            assert_eq!(reference[&id].len(), grads[&id].len());
            for (a, b) in reference[&id].iter().zip(&grads[&id]) {
                // Splitting the tied BF16 projection changes the sum's rounding order.
                assert!((a - b).abs() < 0.01, "{name}: {a} vs {b}");
            }
        }
    }
    Ok(())
}
