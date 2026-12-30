use super::super::oracle;
use super::*;
use crate::{
    graph::{GradientOptions, WithGrad},
    nn::{RotaryDecoder, RotaryDecoderConfig, softmax},
    ptx::{
        mixed::{MixedOptions, tests::cuda_available},
        resident::{AdamGroup, ResidentAdam},
    },
    tensor::{IndexTensor, Parameter, TensorExpr, ValueDType},
    tile::MatMulPrecision,
};

fn rotary(sequence: usize, compact: bool) -> Result<TensorGraph<f32, WithGrad>> {
    let config = RotaryDecoderConfig {
        layers: 2,
        vocab: 128,
        ..RotaryDecoderConfig::RUST_126M
    };
    let model = RotaryDecoder::new(config, 17)?;
    let ids = |name| IndexTensor::input(name, vec![1, sequence]);
    let loss = model.weighted_loss(
        ids("tokens"),
        ids("targets"),
        TensorExpr::input("weights", vec![1, sequence]),
        ValueDType::BF16,
    )?;
    let mut graph = TensorGraph::new();
    let out = graph.add_expr(&loss, false);
    Ok(graph.with_gradients_with_options(
        out,
        GradientOptions {
            compact_softmax: compact,
        },
    ))
}

#[test]
fn suppress_all_square_allocations_including_shared_mask() -> Result<()> {
    let g = rotary(1024, true)?;
    let mut last = HashMap::new();
    let plan = Plan::new(&g, 2, &mut last)?;
    let scheduled = plan.graph_peak(&g, &last)?;
    let original = tnsr_training::memory::logical_peak_bytes(&g)?;
    assert!(scheduled < original);
    assert!(scheduled >= 2 * 12 * 1024 * (12 + 128));
    assert_eq!(Plan::default().graph_peak(&g, &HashMap::new())?, original);
    for n in g.graph.node_indices() {
        if g[n].shape().ends_with(&[1024, 1024]) {
            assert!(!matches!(g[n], TensorGraphNode::Constant { .. }));
            assert!(
                plan.skip.contains(&n),
                "escaping square node {n:?} {}",
                g[n].name()
            );
        }
    }
    for p in &plan.pairs {
        assert!(p.inputs.iter().all(|n| last[n] >= p.backward_position));
        assert!(plan.emits(p.outputs[0]) && plan.emits(p.backward_boundary));
    }
    assert!(Plan::new(&g, 3, &mut last).is_err());
    assert!(Plan::new(&rotary(127, true)?, 2, &mut last).is_err());
    assert!(Plan::new(&rotary(128, false)?, 2, &mut last).is_err());
    Ok(())
}

#[test]
fn streaming_forward_and_gradients_match_independent_oracle() -> Result<()> {
    if !cuda_available() {
        return Ok(());
    }
    check_against_oracle(192, false)
}

#[test]
fn streaming_window_forward_and_gradients_match_independent_oracle() -> Result<()> {
    if !cuda_available() {
        return Ok(());
    }
    for w in [1, 64, 67] {
        check_against_oracle(w, false)?;
    }
    Ok(())
}

#[test]
fn replayed_streaming_forward_and_gradients_match_independent_oracle() -> Result<()> {
    if !cuda_available() {
        return Ok(());
    }
    for w in [67, 192] {
        check_against_oracle(w, true)?;
    }
    Ok(())
}

#[test]
fn streaming_grouped_forward_and_reduced_gradients_match_oracle() -> Result<()> {
    if !cuda_available() {
        return Ok(());
    }
    check_oracle(192, false, 2, 4)?;
    check_oracle(67, true, 2, 4)
}

fn check_against_oracle(w: usize, replay: bool) -> Result<()> {
    check_oracle(w, replay, 3, 1)
}

fn check_oracle(w: usize, replay: bool, kv: usize, group: usize) -> Result<()> {
    // The gradient with respect to the upstream multiplier is O. Reading
    // that gradient checks every output despite resident lifetime reuse.
    let (h, s) = (kv * group, 192);
    let shape = oracle::Shape::new(h, s, 64)?;
    let n = shape.elements()?;
    let data = [(17, n), (23, n / group), (37, n / group), (41, n)].map(|(factor, count)| {
        (0..count)
            .map(|i| (((i * factor + i / 13) % 127) as f32 - 63.) / 64.)
            .collect::<Vec<_>>()
    });
    let [q, k, v, dy] = data
        .each_ref()
        .map(|x| x.iter().copied().map(f64::from).collect::<Vec<_>>());
    // Exercise the decoder's sequence-major packed V on replay as well as
    // head-major V in the ordinary pair.
    let transpose = |x: &[f64], rows: usize, cols: usize| {
        let mut result = vec![0.; x.len()];
        for (i, row) in x.chunks_exact(64).enumerate() {
            let offset = (i % cols * rows + i / cols) * 64;
            result[offset..offset + 64].copy_from_slice(row);
        }
        result
    };
    let v = if replay && group > 1 {
        transpose(&v, s, kv)
    } else {
        v
    };
    let repeat_heads = |values: &[f64]| {
        values
            .chunks_exact(s * 64)
            .flat_map(|head| head.repeat(group))
            .collect::<Vec<_>>()
    };
    let mut reference = oracle::evaluate_window(
        shape,
        oracle::Inputs {
            query: &q,
            key: &repeat_heads(&k),
            value: &repeat_heads(&v),
            incoming: &dy,
        },
        w,
    )?;
    // The oracle sees full BHSD operands. Shared parameters receive the
    // sum of the gradients over the corresponding contiguous query heads.
    for values in [&mut reference.d_key, &mut reference.d_value] {
        let mut summed = vec![0.; n / group];
        for (head, grad) in values.chunks_exact(s * 64).enumerate() {
            let base = head / group * s * 64;
            for (dst, src) in summed[base..].iter_mut().zip(grad) {
                *dst += *src;
            }
        }
        *values = summed;
    }
    if replay && group > 1 {
        reference.d_value = transpose(&reference.d_value, kv, s);
    }
    check(h, s, w, data, replay, |grads| {
        for (actual, expected) in grads.iter().zip([
            &reference.d_query,
            &reference.d_key,
            &reference.d_value,
            &reference.output,
        ]) {
            let actual = actual.iter().copied().map(f64::from).collect::<Vec<_>>();
            let metrics = oracle::error_metrics(expected, &actual)?;
            assert!(
                metrics.finite
                    && metrics.relative_l2 < 0.02
                    && metrics.max_absolute < 0.025 * (n / actual.len()) as f64,
                "{metrics:?}"
            );
        }
        Ok(())
    })
}

#[test]
fn exact_causal_prefix_means_and_gradient_sums_at_8192() -> Result<()> {
    if !cuda_available() {
        return Ok(());
    }
    exact_means(8192, 8192, false)
}

#[test]
fn long_context_streaming_means_and_gradients() -> Result<()> {
    if !cuda_available() {
        return Ok(());
    }
    exact_means(12_288, 512, true)?;
    exact_means(16_384, 16_384, true)
}

fn exact_means(s: usize, window: usize, replay: bool) -> Result<()> {
    // Zero K gives uniform causal probabilities. Two different step
    // functions expose head-stride, diagonal and last-tile mistakes.
    let n = 2 * s * 64;
    let steps = [s / 2, 3 * s / 4];
    let mut v = vec![0.; n];
    let mut dy = vec![0.; n];
    for (h, &cut) in steps.iter().enumerate() {
        for row in 0..s {
            let i = (h * s + row) * 64;
            v[i] = if row < cut { 1. } else { 0. };
            dy[i] = 0.25;
        }
    }
    let data = [vec![0.5; n], vec![0.; n], v, dy];
    check(2, s, window, data, replay, |[dq, dk, dv, output]| {
        let close = |a: f32, b: f64| {
            assert!(
                (f64::from(a) - b).abs() < 0.0003 + 0.012 * b.abs(),
                "{a} vs {b}"
            )
        };
        assert!(dq.iter().all(|&x| x == 0.));
        for (h, &cut) in steps.iter().enumerate() {
            // Accumulate only the queries that can see this key. Evict the
            // right boundary when sliding backward for a finite window.
            let contribution = |row: usize| {
                let end = row + 1;
                let start = end.saturating_sub(window);
                let len = (end - start) as f64;
                let mean = cut.min(end).saturating_sub(start) as f64 / len;
                (mean, 0.25 / len)
            };
            let (mut sum, mut weighted) = (0., 0.);
            for row in (0..s).rev() {
                let i = (h * s + row) * 64;
                let (mean, weight) = contribution(row);
                close(output[i], mean);
                sum += weight;
                weighted += weight * mean;
                if row + window < s {
                    let (old_mean, old_weight) = contribution(row + window);
                    sum -= old_weight;
                    weighted -= old_weight * old_mean;
                }
                close(dv[i], sum);
                let key_grad = 0.0625 * ((if row < cut { sum } else { 0. }) - weighted);
                for &x in &dk[i..i + 64] {
                    close(x, key_grad);
                }
                assert!(
                    output[i + 1..i + 64]
                        .iter()
                        .chain(&dv[i + 1..i + 64])
                        .all(|&x| x == 0.)
                );
            }
        }
        Ok(())
    })
}

fn check(
    h: usize,
    s: usize,
    window: usize,
    data: [Vec<f32>; 4],
    replay: bool,
    verify: impl Fn([&[f32]; 4]) -> Result<()>,
) -> Result<()> {
    let n = h * s * 64;
    let kv = data[1].len() / (s * 64);
    let packed_v = replay && kv != h;
    let params = std::array::from_fn::<_, 4, _>(|i| {
        let shape = if packed_v && i == 2 {
            vec![1, s, kv * 64]
        } else {
            vec![1, data[i].len() / (s * 64), s, 64]
        };
        Parameter::new(data[i].clone(), shape)
    });
    let [q, k, v, dy] = params
        .each_ref()
        .map(|p| TensorExpr::from(p.clone()).cast(ValueDType::BF16));
    let v = if packed_v {
        v.reshape(vec![1, s, kv, 64]).permute(vec![0, 2, 1, 3])
    } else {
        v
    };
    let [k, v] = [k, v].map(|x| {
        if kv == h {
            x
        } else {
            x.reshape(vec![1, kv, 1, s, 64])
                .broadcast(vec![1, kv, h / kv, s, 64])
                .reshape(vec![1, h, s, 64])
        }
    });
    let mask = if window == s {
        RotaryDecoder::causal_mask(s)?
    } else {
        window::mask(s, window, false)?
    };
    let scores = q.matmul(k.transpose()).cast(ValueDType::F32) * 0.125 + mask;
    let output = softmax(scores, 3).cast(ValueDType::BF16).matmul(v);
    // Keep a dependency from dO to O, as in the real decoder. A purely
    // linear objective allows the graph to place dV before the forward pass.
    let o = output.cast(ValueDType::F32);
    let loss = (o.clone() * dy.cast(ValueDType::F32) + o.clone() * o * 0.)
        .reshape(vec![n])
        .reduce_sum(0);
    let mut graph = TensorGraph::new();
    let out = graph.add_expr(&loss, false);
    let graph = graph.with_gradients_with_options(
        out,
        GradientOptions {
            compact_softmax: true,
        },
    );
    let graph = if replay {
        // Preserve the scalar scale and mask, just like decoder checkpoints.
        let mut selected = HashSet::new();
        for n in graph.toposort() {
            if !graph.gradient_metadata().gradient_nodes.contains(&n)
                && (matches!(graph[n], TensorGraphNode::Parameter { .. })
                    || graph.inputs(n).iter().any(|i| selected.contains(i)))
            {
                selected.insert(n);
            }
        }
        let (g, _) = graph.checkpoint_activations(&selected.into_iter().collect::<Vec<_>>())?;
        assert_eq!(Plan::new(&g, 1, &mut HashMap::new())?.primals.len(), 1);
        g
    } else {
        graph
    };
    let mut owner = ResidentAdam::new_with_graph_replay(
        params.iter().cloned().map(|p| (p, 0)).collect(),
        vec![AdamGroup::new(0.)],
    )?;
    owner.begin_step()?;
    let mut exec = owner.mixed_executor_with_options(
        &graph,
        MatMulPrecision::Tf32x3,
        MixedOptions {
            incremental_allocation_reuse: true,
            streaming_attention_layers: 1,
            direct_master_bindings: true,
            ..Default::default()
        },
    )?;
    assert_eq!(exec.info().streaming_attention_pairs, 1);
    assert_eq!(
        exec.info().streaming_grouped_attention_pairs,
        usize::from(kv != h)
    );
    assert_eq!(
        exec.info().streaming_attention_workspace_bytes,
        h * s * 12 * (1 + usize::from(replay))
    );
    assert!(exec.info().immutable_source_bytes < s * s * 4);
    for _ in 0..2 {
        owner.begin_step()?;
        owner.accumulate_mixed(&mut exec, &graph, HashMap::new(), HashMap::new())?;
        owner.step(0.)?;
        let grads = owner.gradients()?;
        verify(params.each_ref().map(|p| grads[&p.id()].as_slice()))?;
    }
    Ok(())
}

#[path = "window.rs"]
mod window;

#[test]
fn checkpointed_attention_elides_primal_and_replayed_squares() -> Result<()> {
    verify_checkpointed_attention(16_384, 128, 2, None, None)
}

#[test]
fn latent_attention_elides_primal_and_replayed_squares() -> Result<()> {
    verify_checkpointed_attention(8192, 256, 4, None, Some(128))?;
    verify_checkpointed_attention(16_384, 256, 4, None, Some(256))
}

#[test]
fn grouped_attention_elides_primal_and_replayed_squares() -> Result<()> {
    // Second case halves the attention projection relative to residual width.
    verify_checkpointed_attention(8192, 128, 2, Some(1), None)?;
    verify_checkpointed_attention(16_384, 256, 2, Some(1), None)
}

fn verify_checkpointed_attention(
    s: usize,
    width: usize,
    heads: usize,
    kv_heads: Option<usize>,
    mla_rank: Option<usize>,
) -> Result<()> {
    // Exercise the same logical score count as a 16-head decoder (2^32 at
    // 16K) with small host weights. Narrow GQA uses eight total query heads.
    let batch = 1024 / width;
    let config = tnsr_lm::ModelConfig {
        base: RotaryDecoderConfig {
            max_sequence: s,
            width,
            heads,
            head_dim: Some(64),
            hidden: 384,
            layers: 4,
            vocab: 128,
            ..RotaryDecoderConfig::RUST_126M
        },
        attention: tnsr_lm::Attention {
            window: Some(512),
            global_every: Some(2),
            kv_heads,
            mla_rank,
        },
    };
    let model = tnsr_lm::Decoder::new(config, 17)?;
    let ids = |name| IndexTensor::input(name, vec![batch, s]);
    let loss = model.weighted_loss(
        ids("tokens"),
        ids("targets"),
        TensorExpr::input("weights", vec![batch, s]),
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
    let g = model.checkpoint_blocks(graph.clone(), 1)?.0;
    let mut last = HashMap::new();
    let plan = Plan::new(&g, 4, &mut last)?;
    assert_eq!(plan.primals.len(), 4);
    assert_eq!(plan.pairs[0].shape, [batch, heads, s, s]);
    let peak = plan.graph_peak(&g, &last)?;
    let retained = model.checkpoint_streaming_blocks(graph, 1)?.0;
    let mut retained_last = HashMap::new();
    let retained_peak =
        Plan::new(&retained, 4, &mut retained_last)?.graph_peak(&retained, &retained_last)?;
    assert!(peak < retained_peak, "{peak} >= {retained_peak}");
    for (&n, f) in &plan.primals {
        assert!(plan.emits(n));
        assert!(f.inputs.iter().all(|n| last[n] == f.position));
    }
    for n in g.graph.node_indices() {
        if g[n].shape().ends_with(&[s, s]) {
            assert!(
                plan.skip.contains(&n),
                "escaping square node {n:?} {}",
                g[n].name()
            );
        }
    }
    // An extra reader invalidates suppression of the original P32 even
    // when its recomputed copy still has a perfectly closed derivative.
    let mut g = g;
    let probability = g.checkpoint_source(plan.pairs[0].quadratic[1]).unwrap();
    let reader = g.graph.add_node(TensorGraphNode::Reshape {
        shape: g[probability].shape().clone(),
    });
    g.graph.add_edge(probability, reader, 0);
    assert!(Plan::new(&g, 4, &mut HashMap::new()).is_err());
    Ok(())
}
