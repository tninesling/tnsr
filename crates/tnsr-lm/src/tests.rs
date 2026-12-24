use super::*;
use std::collections::HashMap;
use tnsr_core::{
    Executor, SimpleExecutor,
    graph::{GradientOptions, TensorGraph},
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
        let mut checked = SimpleExecutor::new();
        checked.execute(&replay, HashMap::new())?;
        assert_eq!(original.get_value(out), checked.get_value(out));
        let gradients = original.get_gradients(&baseline);
        assert_eq!(gradients.len(), model.parameters().iter().count());
        assert!(gradients.values().flatten().all(|x| x.is_finite()));
        assert_eq!(gradients, checked.get_gradients(&replay));
        eprintln!(
            "{precision:?} {stats:?}, peak live bytes {} -> {}",
            original.stats().peak_live_bytes,
            checked.stats().peak_live_bytes
        );
    }
    Ok(())
}
