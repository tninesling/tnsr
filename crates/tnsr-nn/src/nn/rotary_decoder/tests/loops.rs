use super::*;
use serde_json::{from_value, json, to_value};

const DENSE: RotaryDecoderConfig = RotaryDecoderConfig { layers: 4, ..TINY };
const LOOPED: RotaryDecoderConfig = RotaryDecoderConfig {
    layer_loop: Some(LayerLoop {
        start: 1,
        end: 3,
        repeats: 3,
    }),
    ..DENSE
};
const ORDER: [usize; 8] = [0, 1, 2, 1, 2, 1, 2, 3];

#[test]
fn layer_schedule_counts_applications_and_unique_parameters_separately() -> Result<()> {
    assert_eq!(DENSE.layer_order()?, [0, 1, 2, 3]);
    assert_eq!(LOOPED.layer_order()?, ORDER);
    assert_eq!(LOOPED.effective_layers()?, ORDER.len());
    assert_eq!(LOOPED.parameter_count()?, DENSE.parameter_count()?);
    for (start, end, repeats, expected) in [
        (0, 4, 1, vec![0, 1, 2, 3]),
        (0, 4, 2, vec![0, 1, 2, 3, 0, 1, 2, 3]),
        (0, 1, 3, vec![0, 0, 0, 1, 2, 3]),
        (3, 4, 2, vec![0, 1, 2, 3, 3]),
    ] {
        let config = RotaryDecoderConfig {
            layer_loop: Some(LayerLoop {
                start,
                end,
                repeats,
            }),
            ..DENSE
        };
        assert_eq!(config.layer_order()?, expected);
        assert_eq!(config.effective_layers()?, expected.len());
    }
    Ok(())
}

#[test]
fn malformed_loops_are_rejected_for_new_and_restored_decoders() -> Result<()> {
    let model = RotaryDecoder::new(DENSE, 21)?;
    for (start, end, repeats) in [
        (0, 0, 1),
        (1, 3, 0),
        (2, 1, 1),
        (1, 5, 2),
        (0, 2, usize::MAX),
        (1, 2, usize::MAX),
        (0, 1, usize::MAX / 2),
    ] {
        let config = RotaryDecoderConfig {
            layer_loop: Some(LayerLoop {
                start,
                end,
                repeats,
            }),
            ..DENSE
        };
        assert!(config.layer_order().is_err());
        assert!(config.effective_layers().is_err());
        assert!(RotaryDecoder::new(config, 21).is_err());
        assert!(RotaryDecoder::from_parameters(config, model.parameters().clone()).is_err());
    }
    Ok(())
}

fn logits(model: &RotaryDecoder, precision: ValueDType) -> Result<Vec<f32>> {
    Ok(run(model.forward(
        IndexTensor::constant(vec![1, 2, 1, 5], vec![1, 4])?,
        precision,
    )?))
}

#[test]
fn looped_archives_store_one_copy_per_layer_and_dense_archives_keep_the_old_format() -> Result<()> {
    let path = std::env::temp_dir().join(format!(
        "tnsr-loop-{}-{}",
        std::process::id(),
        rand::random::<u64>()
    ));
    std::fs::create_dir(&path)?;
    for config in [DENSE, LOOPED] {
        let model = RotaryDecoder::new(config, 11)?;
        model.parameters().save(&path, to_value(config)?)?;
        let (parameters, encoded) = NamedParameters::load(&path)?;
        if config.layer_loop.is_some() {
            assert_eq!(
                encoded["layer_loop"],
                json!({"start":1,"end":3,"repeats":3})
            );
        } else {
            assert!(encoded.get("layer_loop").is_none());
        }
        assert_eq!(parameters.iter().count(), 2 + 7 * DENSE.layers);
        let loaded = RotaryDecoder::from_parameters(from_value(encoded)?, parameters)?;
        assert_eq!(loaded.config().layer_loop, config.layer_loop);
        assert_eq!(
            logits(&loaded, ValueDType::F32)?,
            logits(&model, ValueDType::F32)?
        );
    }
    std::fs::remove_dir_all(path)?;
    Ok(())
}

fn gradients(model: &RotaryDecoder) -> Result<HashMap<usize, Vec<f32>>> {
    let loss = model.loss(
        IndexTensor::constant(vec![1, 2, 1, 5], vec![1, 4])?,
        IndexTensor::constant(vec![2, 1, 5, 3], vec![1, 4])?,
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
    Ok(cpu.get_gradients(&graph))
}

#[test]
fn shared_block_matches_an_untied_decoder_and_sums_gradients_across_passes() -> Result<()> {
    check_gradients(LOOPED, gradients, true)
}

fn check_gradients(
    config: RotaryDecoderConfig,
    compute: impl Fn(&RotaryDecoder) -> Result<HashMap<usize, Vec<f32>>>,
    check_logits: bool,
) -> Result<()> {
    let shared = RotaryDecoder::new(config, 21)?;
    let expanded = RotaryDecoder::new(
        RotaryDecoderConfig {
            layers: ORDER.len(),
            layer_loop: None,
            ..config
        },
        11,
    )?;
    // Initialize independent parameters at each depth from the hand-expanded order.
    let mut owners = HashMap::new();
    for (name, entry) in expanded.parameters().iter() {
        let source = if let Some(rest) = name.strip_prefix("layer.") {
            let (depth, part) = rest.split_once('.').unwrap();
            format!("layer.{}.{part}", ORDER[depth.parse::<usize>()?])
        } else {
            name.to_owned()
        };
        let weight = shared.parameters().get(&source, entry.parameter.shape())?;
        entry.parameter.set_values(weight.values()?)?;
        owners.insert(entry.parameter.id(), weight.id());
    }
    if check_logits {
        for precision in [ValueDType::F32, ValueDType::BF16] {
            assert_eq!(logits(&shared, precision)?, logits(&expanded, precision)?);
        }
    }
    let actual = compute(&shared)?;
    let mut expected = HashMap::new();
    for (id, grad) in compute(&expanded)? {
        let sum = expected
            .entry(owners[&id])
            .or_insert_with(|| vec![0.; grad.len()]);
        for (slot, g) in sum.iter_mut().zip(grad) {
            *slot += g;
        }
    }
    assert_eq!(actual.len(), shared.parameters().iter().count());
    for (name, entry) in shared.parameters().iter() {
        let id = entry.parameter.id();
        assert_eq!(actual[&id].len(), expected[&id].len());
        assert!(
            expected[&id].iter().any(|&g| g != 0.),
            "missing gradient for {name}"
        );
        for (i, (&g, &target)) in actual[&id].iter().zip(&expected[&id]).enumerate() {
            assert!(
                (g - target).abs() < 1e-5 * (1. + target.abs()),
                "{name}[{i}]: {g} vs {target}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a free CUDA device"]
fn cuda_looped_decoder_sums_shared_gradients_with_streaming_and_fusion() -> Result<()> {
    use crate::{
        ptx::{
            mixed::MixedOptions,
            resident::{AdamGroup, ResidentAdam},
        },
        tile::MatMulPrecision,
    };
    let config = RotaryDecoderConfig {
        vocab: 512,
        width: 128,
        heads: 2,
        hidden: 256,
        max_sequence: 64,
        ..LOOPED
    };
    check_gradients(
        config,
        |model| {
            let tokens = |name| IndexTensor::input(name, vec![1, 64]);
            let loss = model.loss(tokens("tokens"), tokens("targets"), ValueDType::BF16)?;
            let mut graph = TensorGraph::new();
            let out = graph.add_expr(&loss, false);
            let graph = graph.with_gradients_with_options(
                out,
                GradientOptions {
                    compact_softmax: true,
                },
            );
            let mut adam = ResidentAdam::new_adamw_with_graph_replay(
                model
                    .parameters()
                    .iter()
                    .map(|(_, p)| (p.parameter.clone(), 0))
                    .collect(),
                vec![AdamGroup::new(0.)],
            )?;
            adam.set_update_batch_size(8)?;
            adam.begin_step()?;
            let depth = model.config().effective_layers()?;
            let mut exec = adam.mixed_executor_with_options(
                &graph,
                MatMulPrecision::Tf32x3,
                MixedOptions {
                    streaming_attention_layers: depth,
                    swiglu_pair_fusion: true,
                    incremental_allocation_reuse: true,
                    direct_master_bindings: true,
                    ..Default::default()
                },
            )?;
            assert_eq!(exec.info().streaming_attention_pairs, ORDER.len());
            assert_eq!(exec.info().swiglu_pair_backward_regions, ORDER.len());
            for _ in 0..2 {
                adam.begin_step()?;
                adam.accumulate_mixed(
                    &mut exec,
                    &graph,
                    HashMap::new(),
                    HashMap::from([
                        ("tokens".into(), (0..64).collect()),
                        ("targets".into(), (1..65).collect()),
                    ]),
                )?;
                // Zero learning rate and disabled clipping keep both models identical
                // for the replayed update and expose the raw summed gradients.
                adam.step(0.)?;
            }
            adam.gradients()
        },
        false,
    )
}
