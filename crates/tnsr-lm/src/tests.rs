use super::*;
use std::collections::HashMap;
use tnsr_core::{
    Executor, SimpleExecutor,
    graph::{GradientOptions, TensorGraph, TensorGraphNode, WithGrad},
};
use tnsr_nn::LayerLoop;

fn tiny() -> RotaryDecoderConfig {
    RotaryDecoderConfig {
        vocab: 17,
        width: 16,
        heads: 4,
        hidden: 32,
        max_sequence: 16,
        layers: 3,
        ..RotaryDecoderConfig::RUST_126M
    }
}

#[test]
fn legacy_archives_and_capacity() -> Result<()> {
    let base = Preset::M45.config();
    let dense = ModelConfig::from(base);
    assert_eq!(serde_json::to_value(dense)?, serde_json::to_value(base)?);
    let restored: ModelConfig = serde_json::from_value(serde_json::to_value(base)?)?;
    assert_eq!(restored.checkpoint_version(), 1);
    assert_eq!(dense.kv_elements(8192)? * 4, 384 << 20);
    let mut hybrid = ModelConfig {
        base,
        attention: Attention {
            window: Some(512),
            global_every: Some(4),
            kv_heads: None,
            ..Default::default()
        },
    };
    assert_eq!(hybrid.kv_elements(8192)? * 4, 114 << 20);
    assert_eq!(hybrid.parameter_count()?, 44_577_280);
    hybrid.attention.kv_heads = Some(2);
    assert_eq!(hybrid.kv_elements(8192)? * 4, 57 << 19);
    assert_eq!(hybrid.parameter_count()?, 44_577_280 - 12 * 512 * 768);
    let parsed: ModelConfig = serde_json::from_value(serde_json::to_value(hybrid)?)?;
    assert_eq!(parsed.attention, hybrid.attention);
    assert_eq!(parsed.checkpoint_version(), 3);
    Ok(())
}

#[test]
fn logical_depth_and_invalid_settings() -> Result<()> {
    let base = RotaryDecoderConfig {
        layer_loop: Some(LayerLoop {
            start: 1,
            end: 2,
            repeats: 3,
        }),
        ..tiny()
    };
    let cfg = ModelConfig {
        base,
        attention: Attention {
            window: Some(3),
            global_every: Some(2),
            kv_heads: Some(2),
            ..Default::default()
        },
    };
    assert_eq!(cfg.windows()?, vec![Some(3), None, Some(3), None, Some(3)]);
    assert_eq!(ModelConfig::from(base).checkpoint_version(), 2);
    for attention in [
        Attention {
            window: Some(0),
            ..cfg.attention
        },
        Attention {
            window: None,
            ..cfg.attention
        },
        Attention {
            global_every: Some(0),
            ..cfg.attention
        },
        Attention {
            kv_heads: Some(0),
            ..cfg.attention
        },
        Attention {
            kv_heads: Some(3),
            ..cfg.attention
        },
    ] {
        assert!(Decoder::new(ModelConfig { base, attention }, 42).is_err());
    }
    Ok(())
}

#[test]
fn muon_routes_each_physical_projection_once() -> Result<()> {
    let cfg = ModelConfig {
        base: RotaryDecoderConfig {
            layer_loop: Some(LayerLoop {
                start: 1,
                end: 2,
                repeats: 3,
            }),
            ..tiny()
        },
        attention: Attention {
            kv_heads: Some(2),
            ..Attention::default()
        },
    };
    let model = Decoder::new(cfg, 42)?;
    let ids = model.muon_parameter_ids();
    assert_eq!(ids.len(), cfg.layers * 5);
    for (name, p) in model.parameters().iter() {
        let projection = ["qkv", "out", "up", "gate", "down"]
            .iter()
            .any(|part| name.ends_with(&format!(".{part}.weight")));
        assert_eq!(ids.contains(&p.parameter.id()), projection, "{name}");
    }
    Ok(())
}

#[test]
fn band_includes_current_and_excludes_future() -> Result<()> {
    let cfg = ModelConfig {
        base: tiny(),
        attention: Attention {
            window: Some(3),
            global_every: Some(2),
            kv_heads: None,
            ..Default::default()
        },
    };
    for (i, mask) in cfg.masks(6)?.into_iter().enumerate() {
        let values = SimpleExecutor::new().execute(&mask.into(), HashMap::new())?;
        for q in 0..6 {
            for k in 0..6 {
                let visible = k <= q && (i == 1 || k + 3 > q);
                assert_eq!(
                    values[q * 6 + k],
                    if visible { 0. } else { f32::NEG_INFINITY }
                );
            }
        }
    }
    Ok(())
}

#[test]
fn checkpoint_gradients_match_for_grouped_looped_hybrid() -> Result<()> {
    let base = RotaryDecoderConfig {
        layer_loop: Some(LayerLoop {
            start: 0,
            end: 2,
            repeats: 2,
        }),
        ..tiny()
    };
    let model = Decoder::new(
        ModelConfig {
            base,
            attention: Attention {
                window: Some(3),
                global_every: Some(2),
                kv_heads: Some(2),
                ..Default::default()
            },
        },
        17,
    )?;
    for precision in [ValueDType::F32, ValueDType::BF16] {
        let ids = IndexTensor::constant(vec![1, 2, 3, 4, 5, 6], vec![1, 6])?;
        let loss = model.loss(ids.clone(), ids, precision)?;
        let mut graph = TensorGraph::new();
        let out = graph.add_expr(&loss, false);
        let baseline = graph.with_gradients_with_options(
            out,
            GradientOptions {
                compact_softmax: true,
            },
        );
        let (replay, stats) = model.checkpoint_ffn(baseline.clone())?;
        assert!(stats.recomputed_nodes >= 2 * base.effective_layers()?);
        let mut original = SimpleExecutor::new();
        original.execute(&baseline, HashMap::new())?;
        let gradients = original.get_gradients(&baseline);
        assert_eq!(gradients.len(), model.parameters().iter().count());
        assert!(gradients.values().flatten().all(|x| x.is_finite()));
        let mut policy = ActivationPolicy {
            checkpoint_blocks: std::num::NonZeroUsize::new(2),
            ..Default::default()
        };
        let streaming = policy.apply(&model, baseline.clone(), true)?;
        policy.replay_attention = true;
        let full = policy.apply(&model, baseline.clone(), true)?;
        assert!(streaming.1.recomputed_nodes > stats.recomputed_nodes);
        assert!(full.1.recomputed_nodes > streaming.1.recomputed_nodes);
        // Every logical layer has a QK and a probability/value product.
        // Only full replay may clone them and their quadratic dependencies.
        let attention_products = |g: &TensorGraph<f32, WithGrad>| {
            g.graph
                .node_indices()
                .skip(baseline.len())
                .filter(|&n| {
                    matches!(g[n], TensorGraphNode::MatMul { .. }) && g[n].shape().len() == 4
                })
                .count()
        };
        assert_eq!(attention_products(&streaming.0), 0);
        assert_eq!(attention_products(&full.0), 2 * base.effective_layers()?);
        for (graph, info) in [(replay, stats), streaming, full] {
            let mut checked = SimpleExecutor::new();
            checked.execute(&graph, HashMap::new())?;
            assert_eq!(original.get_value(out), checked.get_value(out));
            assert_eq!(gradients, checked.get_gradients(&graph));
            eprintln!(
                "{precision:?} {info:?}, peak live bytes {} -> {}",
                original.stats().peak_live_bytes,
                checked.stats().peak_live_bytes
            );
        }
    }
    Ok(())
}

#[test]
fn block_boundaries_and_invalid_requests() -> Result<()> {
    let bad_policy = ActivationPolicy {
        replay_attention: true,
        ..Default::default()
    };
    assert!(bad_policy.validate(3).is_err());
    let model = Decoder::new(tiny(), 17)?;
    let ids = IndexTensor::constant(vec![1, 2, 3], vec![1, 3])?;
    let mut graph = TensorGraph::new();
    let out = graph.add_expr(&model.loss(ids.clone(), ids, ValueDType::F32)?, false);
    let baseline = graph.with_gradients(out);
    let (one, first) = model.checkpoint_blocks(baseline.clone(), 1)?;
    let (_, two) = model.checkpoint_blocks(baseline.clone(), 2)?;
    let (_, all) = model.checkpoint_blocks(baseline.clone(), 3)?;
    assert!(first.recomputed_nodes < two.recomputed_nodes);
    assert!(two.recomputed_nodes < all.recomputed_nodes);
    assert!(model.checkpoint_blocks(one, 1).is_err());
    assert!(model.checkpoint_blocks(baseline.clone(), 0).is_err());
    assert!(model.checkpoint_blocks(baseline.clone(), 4).is_err());
    let other = Decoder::new(tiny(), 19)?;
    assert!(other.checkpoint_blocks(baseline, 1).is_err());
    Ok(())
}

#[test]
fn chunked_projection_preserves_tied_decoder_gradients() -> Result<()> {
    let model = Decoder::new(
        ModelConfig {
            base: RotaryDecoderConfig {
                layers: 1,
                ..tiny()
            },
            attention: Attention {
                window: Some(2),
                global_every: None,
                kv_heads: Some(2),
                ..Default::default()
            },
        },
        42,
    )?;
    let tokens = IndexTensor::constant(vec![1, 1, 2, 3, 1, 4], vec![2, 3])?;
    let targets = IndexTensor::constant(vec![2, 16, 4, 5, 5, 1], vec![2, 3])?;
    let weights = Tensor::constant(vec![0., 0.25, 0.125, 0., 0.5, 0.125], vec![2, 3]);
    let chunks = [
        IndexTensor::constant(vec![2, 16, 4, 5], vec![4])?,
        IndexTensor::constant(vec![5, 1], vec![2])?,
    ];
    for precision in [ValueDType::F32, ValueDType::BF16] {
        let run = |loss: Tensor, chunked: bool| -> Result<_> {
            let mut graph = TensorGraph::new();
            let out = graph.add_expr(&loss, false);
            let mut graph = graph.with_gradients_with_options(
                out,
                GradientOptions {
                    compact_softmax: true,
                },
            );
            if chunked {
                let (replayed, _) = model.checkpoint_blocks(graph.clone(), 1)?;
                assert!(tnsr_nn::checkpoint_linear_logits(replayed).is_err());
                let policy = ActivationPolicy {
                    checkpoint_blocks: std::num::NonZeroUsize::new(1),
                    ..Default::default()
                };
                graph = policy.apply_with_logits(&model, graph, true)?.0;
                assert!(model.checkpoint_ffn(graph.clone()).is_err());
            }
            let mut exec = SimpleExecutor::new();
            exec.execute(&graph, HashMap::new())?;
            Ok((exec.get_value(out).unwrap(), exec.get_gradients(&graph)))
        };
        let (loss, grads) = run(
            model.weighted_loss(tokens.clone(), targets.clone(), weights.clone(), precision)?,
            false,
        )?;
        let (chunked_loss, chunked_grads) = run(
            model.chunked_weighted_loss(tokens.clone(), &chunks, weights.clone(), precision)?,
            true,
        )?;
        assert_eq!(loss, chunked_loss);
        assert_eq!(grads.len(), chunked_grads.len());
        for (name, param) in model.parameters().iter() {
            let id = param.parameter.id();
            let epsilon = if precision == ValueDType::BF16 {
                0.01
            } else {
                1e-6
            };
            for (a, b) in grads[&id].iter().zip(&chunked_grads[&id]) {
                assert!((a - b).abs() < epsilon, "{precision:?} {name}: {a} vs {b}");
            }
        }
    }
    Ok(())
}

#[test]
fn combined_replay_releases_each_chunks_logits_before_the_next_projection() -> Result<()> {
    let model = Decoder::new(tiny(), 42)?;
    let chunks = [4, 4, 4, 3].map(|n| IndexTensor::constant(vec![1; n], vec![n]).unwrap());
    let loss = model.chunked_weighted_loss(
        IndexTensor::constant(vec![2; 15], vec![1, 15])?,
        &chunks,
        Tensor::constant(vec![1. / 15.; 15], vec![1, 15]),
        ValueDType::BF16,
    )?;
    let mut graph = TensorGraph::new();
    let out = graph.add_expr(&loss, false);
    let graph = graph.with_gradients(out);
    let mut reference = SimpleExecutor::new();
    reference.execute(&graph, HashMap::new())?;
    let block = ActivationPolicy {
        checkpoint_blocks: std::num::NonZeroUsize::new(1),
        ..Default::default()
    };
    for policy in [
        ActivationPolicy::default(),
        ActivationPolicy {
            checkpoint_ffn: true,
            ..Default::default()
        },
        block,
        ActivationPolicy {
            replay_attention: true,
            ..block
        },
    ] {
        let (g, stats) = policy.apply_with_logits(&model, graph.clone(), true)?;
        let expected_logits = chunks.len() * 2; // matmul and cast
        let (_, baseline) = policy.apply(&model, graph.clone(), true)?;
        assert_eq!(
            stats.recomputed_nodes,
            baseline.recomputed_nodes + expected_logits
        );
        let order = g.toposort();
        let live = tnsr_core::graph::liveness::analyze(&g, &order);
        let mut previous_end = None;
        let mut count = 0;
        for (pos, &node) in order.iter().enumerate() {
            if matches!(
                g[node],
                TensorGraphNode::IndexedCrossEntropy { .. }
                    | TensorGraphNode::IndexedCrossEntropyBackward { .. }
            ) {
                let logits = g.inputs(node)[0];
                let projection = g.inputs(logits)[0];
                let start = order.iter().position(|&n| n == projection).unwrap();
                assert!(previous_end.is_none_or(|end| end < start));
                assert_eq!(live.last_use(logits), Some(pos));
                previous_end = Some(pos);
                count += 1;
            }
        }
        assert_eq!(count, 2 * chunks.len());
        let mut exec = SimpleExecutor::new();
        exec.execute(&g, HashMap::new())?;
        assert_eq!(reference.get_value(out), exec.get_value(out));
        assert_eq!(reference.get_gradients(&graph), exec.get_gradients(&g));
    }
    Ok(())
}

mod latent;
mod qat;
