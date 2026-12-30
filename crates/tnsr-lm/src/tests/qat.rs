use super::*;
use tnsr_core::quantization::{WeightFormat, fake_quantize};

const MIXED: WeightPolicy = WeightPolicy {
    matrices: WeightFormat::Q4_0,
    embedding: WeightFormat::Q8_0,
};

fn fixture() -> Result<Decoder> {
    Decoder::new(
        ModelConfig {
            base: RotaryDecoderConfig {
                width: 32,
                hidden: 48, // down.weight has partial blocks and must stay dense.
                layers: 1,
                layer_loop: Some(LayerLoop {
                    start: 0,
                    end: 1,
                    repeats: 2,
                }),
                ..tiny()
            },
            attention: Attention {
                window: Some(2),
                global_every: Some(2),
                kv_heads: Some(2),
                ..Default::default()
            },
        },
        31,
    )
}

// A dense decoder initialized to the simulated export values is an independent
// reference for the loss and for straight-through gradients w.r.t. each master.
fn decoded(model: &Decoder) -> Result<Decoder> {
    let mut params = NamedParameters::default();
    for (name, entry) in model.parameters().iter() {
        let shape = entry.parameter.shape();
        let values = entry.parameter.values()?;
        let data = match shape.as_slice() {
            [_, 32] => fake_quantize(
                &values,
                32,
                if name == "token.weight" {
                    WeightFormat::Q8_0
                } else {
                    WeightFormat::Q4_0
                },
            )?,
            _ => values,
        };
        params.insert(name.to_owned(), data, shape.clone(), entry.group.clone())?;
    }
    Decoder::from_parameters(model.config(), params)
}

#[test]
fn one_quantizer_per_physical_matrix_reloads_updated_masters() -> Result<()> {
    let model = fixture()?;
    let tokens = IndexTensor::constant(vec![1, 2, 1, 3], vec![1, 4])?;
    let expression = model.qat_forward(tokens.clone(), ValueDType::BF16, MIXED)?;
    let mut graph = TensorGraph::new();
    graph.add_expr(&expression, false);
    let mut quantized = HashMap::new();
    for node in graph.graph.node_indices() {
        if let TensorGraphNode::FakeQuantize { format, .. } = graph[node] {
            let input = graph.inputs(node)[0];
            let TensorGraphNode::Parameter { id, .. } = graph[input] else {
                panic!("quantization must directly read a master matrix")
            };
            assert!(quantized.insert(id, format).is_none());
        }
    }
    assert_eq!(quantized.len(), 5);
    for (name, entry) in model.parameters().iter() {
        let expected = match name {
            "token.weight" => Some(WeightFormat::Q8_0),
            "layer.0.down.weight" => None,
            _ if entry.parameter.shape().len() == 2 => Some(WeightFormat::Q4_0),
            _ => None,
        };
        assert_eq!(
            quantized.get(&entry.parameter.id()).copied(),
            expected,
            "{name}"
        );
    }
    let mut exec = SimpleExecutor::new();
    let before = exec.execute(&graph, HashMap::new())?;
    let embedding = model.parameters().get("token.weight", &[17, 32])?;
    let mut values = embedding.values()?;
    values[32] += 0.5;
    embedding.set_values(values)?;
    let after = exec.execute(&graph, HashMap::new())?;
    assert_ne!(before, after);
    let expected = decoded(&model)?.forward(tokens, ValueDType::BF16)?;
    assert_eq!(after, exec.execute(&expected.into(), HashMap::new())?);
    Ok(())
}

#[test]
fn straight_through_gradients_match_decoded_weights_and_chunked_classifier() -> Result<()> {
    let model = fixture()?;
    let reference = decoded(&model)?;
    let tokens = IndexTensor::constant(vec![1, 2, 1, 3], vec![1, 4])?;
    let targets = IndexTensor::constant(vec![2, 1, 3, 4], vec![1, 4])?;
    let chunks = [
        IndexTensor::constant(vec![2, 1, 3], vec![3])?,
        IndexTensor::constant(vec![4], vec![1])?,
    ];
    let weights = Tensor::constant(vec![0., 0.25, 0.5, 0.25], vec![1, 4]);
    for precision in [ValueDType::F32, ValueDType::BF16] {
        let run = |model: &Decoder, policy: WeightPolicy, chunked: bool| -> Result<_> {
            let loss = if chunked {
                model.qat_chunked_weighted_loss(
                    tokens.clone(),
                    &chunks,
                    weights.clone(),
                    precision,
                    policy,
                )?
            } else {
                model.qat_weighted_loss(
                    tokens.clone(),
                    targets.clone(),
                    weights.clone(),
                    precision,
                    policy,
                )?
            };
            let mut graph = TensorGraph::new();
            let out = graph.add_expr(&loss, false);
            if policy == WeightPolicy::F32 {
                assert!(
                    !graph
                        .graph
                        .node_weights()
                        .any(|n| matches!(n, TensorGraphNode::FakeQuantize { .. }))
                );
            }
            let mut graph = graph.with_gradients_with_options(
                out,
                GradientOptions {
                    compact_softmax: true,
                },
            );
            if chunked {
                graph = tnsr_nn::checkpoint_linear_logits(graph)?.0;
            } else if policy == MIXED {
                graph = if precision == ValueDType::F32 {
                    model.checkpoint_ffn(graph)?.0
                } else {
                    model.checkpoint_blocks(graph, 1)?.0
                };
            }
            let mut exec = SimpleExecutor::new();
            exec.execute(&graph, HashMap::new())?;
            Ok((exec.get_value(out).unwrap(), exec.get_gradients(&graph)))
        };
        let mut full = None;
        for chunked in [false, true] {
            let (loss, grads) = run(&model, MIXED, chunked)?;
            let (expected, reference_grads) = run(&reference, WeightPolicy::F32, chunked)?;
            assert_eq!(loss, expected);
            assert_eq!(full.get_or_insert(loss.clone()), &loss);
            assert_eq!(grads.len(), model.parameters().iter().count());
            for (name, entry) in model.parameters().iter() {
                let param = &entry.parameter;
                let reference_id = reference.parameters().get(name, param.shape())?.id();
                let actual = &grads[&param.id()];
                let expected = &reference_grads[&reference_id];
                assert!(actual.iter().any(|&g| g != 0.), "{name}");
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() <= 1e-6, "{precision:?} {name}: {a} vs {b}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn partial_rows_stay_dense_even_when_total_length_is_aligned() -> Result<()> {
    let model = Decoder::new(
        RotaryDecoderConfig {
            width: 16,
            hidden: 48,
            vocab: 18,
            layers: 1,
            ..tiny()
        },
        42,
    )?;
    let tokens = IndexTensor::constant(vec![1, 2, 3], vec![1, 3])?;
    let dense = model.forward(tokens.clone(), ValueDType::F32)?;
    let mixed = model.qat_forward(tokens, ValueDType::F32, MIXED)?;
    let mut graph = TensorGraph::new();
    graph.add_expr(&mixed, false);
    assert!(
        !graph
            .graph
            .node_weights()
            .any(|n| matches!(n, TensorGraphNode::FakeQuantize { .. }))
    );
    let mut exec = SimpleExecutor::new();
    assert_eq!(
        exec.execute(&graph, HashMap::new())?,
        exec.execute(&dense.into(), HashMap::new())?
    );
    Ok(())
}
