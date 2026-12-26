//! Opt-in device gate for the 1K and 2K replay discrepancies. Compare the
//! first raw gradients before clipping can spread a mismatch to every tensor.
//! Keep the order of the original operations fixed. Otherwise the CUDA planner
//! can fuse different FP32 regions before a BF16 rounding boundary, even when
//! no activations are recomputed. See docs/framework-qualification.md for
//! the separate comparison against the default, unscheduled graph.
#![cfg(feature = "cuda")]

use anyhow::{Result, ensure};
use std::collections::{BTreeMap, HashMap};
use tnsr::{
    graph::{GradientOptions, TensorGraph},
    ptx::{
        mixed::MixedOptions,
        resident::{AdamGroup, ResidentAdam},
    },
    tensor::{IndexTensor, ValueDType},
    tile::MatMulPrecision,
};
use tnsr_lm::{ActivationPolicy, Attention, Decoder, ModelConfig, Preset};

struct Sample {
    loss: f32,
    grads: BTreeMap<String, Vec<f32>>,
}

fn sample(s: usize, attention: Attention, policy: ActivationPolicy) -> Result<Sample> {
    let config = ModelConfig {
        base: Preset::M45.config(),
        attention,
    };
    let model = Decoder::new(config, 42)?;
    let input = |name| IndexTensor::input(name, vec![1, s]);
    let loss = model.loss(input("tokens"), input("targets"), ValueDType::BF16)?;
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&loss, false);
    let graph = graph.with_gradients_with_options(
        output,
        GradientOptions {
            compact_softmax: true,
        },
    );
    let graph = if !policy.checkpoint_ffn && policy.checkpoint_blocks.is_none() {
        graph.checkpoint_reference()?
    } else {
        policy.apply(&model, graph, true)?.0
    };
    let group = AdamGroup {
        beta2: 0.95,
        ..AdamGroup::new(1e-4)
    };
    let mut owner = ResidentAdam::new_adamw_with_graph_replay(
        model
            .parameters()
            .iter()
            .map(|(_, p)| {
                (
                    p.parameter.clone(),
                    usize::from(p.parameter.shape().len() == 1),
                )
            })
            .collect(),
        vec![
            AdamGroup {
                weight_decay: 0.1,
                ..group.clone()
            },
            group,
        ],
    )?;
    owner.set_update_batch_size(8)?;
    owner.begin_step()?;
    let mut exec = owner.mixed_executor_with_options(
        &graph,
        MatMulPrecision::Tf32x3,
        MixedOptions {
            swiglu_pair_fusion: true,
            streaming_attention_layers: config.layers,
            incremental_allocation_reuse: true,
            direct_master_bindings: true,
            ..Default::default()
        },
    )?;
    ensure!(
        exec.info().swiglu_pair_forward_regions == config.layers
            && exec.info().swiglu_pair_backward_regions == config.layers,
        "incomplete SwiGLU fusion"
    );
    let ids = (0..=s)
        .map(|i| u32::try_from((i * 17 + 3) % config.vocab))
        .collect::<Result<Vec<_>, _>>()?;
    let indices = HashMap::from([
        ("tokens".into(), ids[..s].to_vec()),
        ("targets".into(), ids[1..].to_vec()),
    ]);
    owner.accumulate_mixed(&mut exec, &graph, HashMap::new(), indices)?;
    let loss = exec.read(output)?[0];
    let step = owner.step(0.)?;
    ensure!(
        loss.is_finite() && step.gradient_scale == 1. && step.gradient_norm > 0.,
        "invalid raw gradient sample"
    );
    let mut by_id = owner.gradients()?;
    let grads = model
        .parameters()
        .iter()
        .map(|(name, p)| (name.to_owned(), by_id.remove(&p.parameter.id()).unwrap()))
        .collect();
    ensure!(by_id.is_empty(), "unmapped gradients");
    Ok(Sample { loss, grads })
}

#[test]
#[ignore = "requires an exclusive CUDA turn"]
fn first_replayed_gradients_match_at_1k_and_2k() -> Result<()> {
    let mut failures = 0;
    for s in [1024, 2048] {
        for attention in [
            Attention::default(),
            Attention {
                window: Some(512),
                global_every: Some(4),
                ..Default::default()
            },
        ] {
            let baseline = sample(s, attention, ActivationPolicy::default())?;
            for interval in [0, 1, 2] {
                let policy = ActivationPolicy {
                    checkpoint_ffn: interval == 0,
                    checkpoint_blocks: std::num::NonZeroUsize::new(interval),
                    replay_attention: false,
                };
                let replay = sample(s, attention, policy)?;
                assert_eq!(baseline.grads.len(), replay.grads.len());
                if baseline.loss.to_bits() != replay.loss.to_bits() {
                    eprintln!(
                        "s={s} {attention:?} {policy:?} losses {} vs {}",
                        baseline.loss, replay.loss
                    );
                    failures += 1;
                }
                for (name, a) in &baseline.grads {
                    let b = &replay.grads[name];
                    assert_eq!(a.len(), b.len());
                    let mut different = 0;
                    let mut peak = 0f32;
                    for (&x, &y) in a.iter().zip(b) {
                        ensure!(
                            x.is_finite() && y.is_finite(),
                            "nonfinite gradient in {name}"
                        );
                        different += usize::from(x.to_bits() != y.to_bits());
                        peak = peak.max((x - y).abs());
                    }
                    if different > 0 {
                        eprintln!(
                            "s={s} {attention:?} {policy:?} {name} {different}/{} different max_abs={peak:e}",
                            a.len()
                        );
                        failures += 1;
                    }
                }
            }
        }
    }
    ensure!(
        failures == 0,
        "{failures} mismatched losses or gradient tensors"
    );
    Ok(())
}
