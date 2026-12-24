use super::*;
use crate::{Executor, SimpleExecutor, tensor::Parameter};
use std::collections::HashMap;

#[test]
fn uneven_chunks_match_dense_with_masks_and_shared_classifier() -> Result<()> {
    const N: usize = 129;
    const V: usize = 257;
    const D: usize = 4;
    let x = Parameter::new(
        (0..N * D).map(|i| ((i % 11) as f32 - 5.) / 8.).collect(),
        vec![N, D],
    );
    let w = Parameter::new(
        (0..V * D).map(|i| ((i % 17) as f32 - 8.) / 4.).collect(),
        vec![V, D],
    );
    let targets = (0..N)
        .map(|i| u32::try_from(i * 2).unwrap())
        .collect::<Vec<_>>();
    let chunks = targets
        .chunks(16)
        .map(|ys| IndexTensor::constant(ys.to_vec(), vec![ys.len()]))
        .collect::<Result<Vec<_>>>()?;
    let weights = Tensor::constant((0..N).map(|i| (i % 3) as f32 / 128.).collect(), vec![N]);
    let dense = Tensor::from(x.clone())
        .matmul(Tensor::from(w.clone()).transpose())
        .indexed_cross_entropy_indices(IndexTensor::constant(targets, vec![N])?);
    let mut g = TensorGraph::new();
    let out = g.add_expr(&(dense * weights.clone()).reduce_sum(0), false);
    let g = g.with_gradients(out);
    let mut baseline = SimpleExecutor::new();
    baseline.execute(&g, HashMap::new())?;
    let expected = baseline.get_gradients(&g);
    let expected_loss = baseline.get_value(out).unwrap();
    let loss = chunked_linear_cross_entropy(
        x.clone().into(),
        w.clone().into(),
        &chunks,
        weights,
        ValueDType::F32,
    )?;
    let mut g = TensorGraph::new();
    let out = g.add_expr(&loss, false);
    let (g, stats) = checkpoint_linear_logits(g.with_gradients(out))?;
    assert_eq!(stats.recomputed_nodes, chunks.len());
    assert!(
        !g.graph
            .node_weights()
            .any(|node| node.shape().contains(&V) && node.shape().contains(&N))
    );
    let mut exec = SimpleExecutor::new();
    exec.execute(&g, HashMap::new())?;
    assert_eq!(expected_loss, exec.get_value(out).unwrap());
    let grads = exec.get_gradients(&g);
    for (id, values) in expected {
        for (a, b) in values.iter().zip(&grads[&id]) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }
    assert_eq!(&grads[&x.id()][..D], &[0.; D]);
    let peak = exec.stats().peak_live_bytes;
    let reference = baseline.stats().peak_live_bytes;
    eprintln!("Peak live CPU bytes {reference} -> {peak}");
    assert!(peak < reference, "expected a lower CPU live peak");
    Ok(())
}

#[test]
fn rejects_invalid_partitions_and_bad_target_in_masked_row() -> Result<()> {
    let build = |chunks: &[IndexTensor]| {
        chunked_linear_cross_entropy(
            Tensor::constant(vec![1., 2.], vec![2, 1]),
            Tensor::constant(vec![2., 4.], vec![2, 1]),
            chunks,
            Tensor::constant(vec![0., 1.], vec![2]),
            ValueDType::F32,
        )
    };
    assert!(build(&[]).is_err());
    for shape in [vec![1], vec![0], vec![1, 2], vec![3]] {
        assert!(build(&[IndexTensor::input("t", shape)]).is_err());
    }
    let loss = build(&[
        IndexTensor::input("a", vec![1]),
        IndexTensor::input("b", vec![1]),
    ])?;
    let g: TensorGraph<f32> = loss.into();
    let input = |id| HashMap::from([("a".into(), vec![id]), ("b".into(), vec![1])]);
    let mut exec = SimpleExecutor::new();
    assert!(
        exec.execute_with_indices(&g, HashMap::new(), input(2))
            .is_err()
    );
    assert!(exec.execute_with_indices(&g, HashMap::new(), input(0))?[0].is_finite());
    Ok(())
}
