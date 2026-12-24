use anyhow::Result;
use std::collections::HashMap;
use tnsr::{
    Executor, SimpleExecutor,
    graph::{CheckpointStats, GradientOptions, NodeIndex, TensorGraph, TensorGraphNode, WithGrad},
    nn::{RotaryDecoder, RotaryDecoderConfig},
    tensor::{IndexTensor, Parameter, TensorExpr, ValueDType},
};

type Run = (Vec<f32>, HashMap<usize, Vec<f32>>, usize);

fn evaluate(graph: &TensorGraph<f32, WithGrad>, loss: NodeIndex) -> Result<Run> {
    let mut executor = SimpleExecutor::new();
    executor.execute(graph, HashMap::new())?;
    Ok((
        executor.get_value(loss).unwrap(),
        executor.get_gradients(graph),
        executor.stats().peak_live_bytes,
    ))
}

fn parity_and_savings(
    baseline: &TensorGraph<f32, WithGrad>,
    replay: &TensorGraph<f32, WithGrad>,
    loss: NodeIndex,
) -> Result<()> {
    assert_eq!(
        baseline.gradient_metadata().param_to_grad,
        replay.gradient_metadata().param_to_grad
    );
    assert_eq!(baseline.toposort().last(), replay.toposort().last());
    let (loss_a, grads_a, bytes_a) = evaluate(baseline, loss)?;
    let (loss_b, grads_b, bytes_b) = evaluate(replay, loss)?;
    assert!(!grads_a.is_empty());
    assert!(
        loss_a
            .iter()
            .chain(grads_a.values().flatten())
            .all(|x| x.is_finite())
    );
    // The operation DAG retains each arithmetic and storage boundary.
    assert_eq!(loss_a, loss_b);
    assert_eq!(grads_a, grads_b);
    eprintln!("CPU peak live bytes before={bytes_a} after={bytes_b}");
    assert!(bytes_b < bytes_a, "{bytes_b} >= {bytes_a}");
    Ok(())
}

#[test]
fn chain_replays_and_releases_activations() -> Result<()> {
    let p = Parameter::new(vec![0.125f32; 1024], vec![1024]);
    let mut x = TensorExpr::from(p);
    for _ in 0..24 {
        x = (-x).exp();
    }
    let mut graph = TensorGraph::new();
    let loss = graph.add_expr(&x.mean_all(), false);
    let plain = graph.with_gradients(loss);
    let (replay, stats) = plain.clone().checkpoint_every(8)?;
    assert!(stats.recomputed_nodes > 0 && stats.redirected_edges > 0);
    assert_eq!(replay.len(), plain.len() + stats.recomputed_nodes);
    let reference = plain.clone().checkpoint_reference()?;
    assert_eq!(reference.len(), plain.len());
    assert_eq!(
        reference.toposort(),
        replay
            .toposort()
            .into_iter()
            .filter(|&n| replay.checkpoint_source(n).is_none())
            .collect::<Vec<_>>()
    );
    assert!(replay.clone().checkpoint_reference().is_err());
    assert!(reference.clone().checkpoint_every(2).is_err());
    parity_and_savings(&plain, &replay, loss)?;
    assert_eq!(
        replay.clone().without_gradients().len(),
        plain.clone().without_gradients().len()
    );
    assert!(replay.checkpoint_every(2).is_err());
    assert!(plain.clone().checkpoint_every(0).is_err());
    assert!(
        plain
            .clone()
            .checkpoint_activations(&[NodeIndex::end()])
            .is_err()
    );
    let grad = *plain
        .gradient_metadata()
        .gradient_nodes
        .iter()
        .next()
        .unwrap();
    assert!(plain.clone().checkpoint_activations(&[grad]).is_err());
    let (unchanged, stats) = plain.clone().checkpoint_every(1)?;
    assert_eq!(stats, CheckpointStats::default());
    assert_eq!(unchanged.toposort(), plain.toposort());
    Ok(())
}

#[test]
fn mixed_decoder_replays_feed_forward_projections() -> Result<()> {
    let config = RotaryDecoderConfig {
        vocab: 11,
        width: 8,
        hidden: 24,
        layers: 4,
        heads: 1,
        max_sequence: 32,
        ..RotaryDecoderConfig::RUST_126M
    };
    let decoder = RotaryDecoder::new(config, 1219)?;
    let ids = IndexTensor::constant((0..32).map(|i| i % 11).collect(), vec![1, 32])?;
    for precision in [ValueDType::F32, ValueDType::BF16] {
        let loss = decoder.loss(ids.clone(), ids.clone(), precision)?;
        let mut graph = TensorGraph::new();
        let output = graph.add_expr(&loss, false);
        let selected: Vec<_> = graph
            .graph
            .node_indices()
            .filter(|&n| matches!(graph[n].shape().as_slice(), [1, 32, 24] | [32, 24]))
            .collect();
        let graph = graph.with_gradients_with_options(
            output,
            GradientOptions {
                compact_softmax: true,
            },
        );
        let (replay, stats) = graph.clone().checkpoint_activations(&selected)?;
        assert!(stats.recomputed_nodes >= config.layers * 2);
        eprintln!("{precision:?}: {stats:?}");
        parity_and_savings(&graph, &replay, output)?;
    }
    Ok(())
}

#[test]
fn repeated_operand_keeps_slot_order_and_forward_sinks() -> Result<()> {
    let x = TensorExpr::from(Parameter::new(vec![1f32, 2., 3.], vec![3])).exp();
    let loss = (x.clone() * x.clone() + x).mean_all();
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&loss, false);
    let activation = graph
        .graph
        .node_indices()
        .find(|&n| matches!(graph[n], TensorGraphNode::Unary { .. }))
        .unwrap();
    let baseline = graph.with_gradients(output);
    let (replay, stats) = baseline
        .clone()
        .checkpoint_activations(&[activation, activation])?;
    assert_eq!(stats.recomputed_nodes, 1);
    assert!(stats.redirected_edges >= 2);
    let copies: Vec<_> = replay
        .graph
        .node_indices()
        .filter_map(|n| replay.checkpoint_source(n))
        .collect();
    assert_eq!(copies, vec![activation]);
    assert!(baseline.checkpoint_source(activation).is_none());
    assert!(replay.checkpoint_source(NodeIndex::end()).is_none());
    let (a, b, _) = evaluate(&baseline, output)?;
    let (c, d, _) = evaluate(&replay, output)?;
    assert_eq!(a, c);
    assert_eq!(b, d);
    Ok(())
}
