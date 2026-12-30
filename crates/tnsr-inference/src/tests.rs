use super::*;
use std::collections::HashMap;
use tnsr_core::{
    Executor, SimpleExecutor,
    tensor::{IndexTensor, ValueDType},
};

fn reference(model: &RotaryDecoder, ids: &[u32]) -> Result<Vec<f32>> {
    let input = IndexTensor::constant(ids.to_owned(), vec![1, ids.len()])?;
    let logits = model
        .forward(input, ValueDType::F32)?
        .narrow(1, ids.len() - 1, 1);
    SimpleExecutor::new().execute(&logits.into(), HashMap::new())
}

#[test]
fn looped_checkpoint_matches_graph_after_chunking_and_reset() -> Result<()> {
    use std::fs;
    use tnsr_core::parameters::NamedParameters;
    use tnsr_nn::LayerLoop;

    let config = RotaryDecoderConfig {
        vocab: 37,
        width: 12,
        heads: 3,
        hidden: 27,
        layers: 4,
        layer_loop: Some(LayerLoop {
            start: 1,
            end: 3,
            repeats: 3,
        }),
        max_sequence: 8,
        ..RotaryDecoderConfig::RUST_126M
    };
    let model = RotaryDecoder::new(config, 42)?;
    let path = std::env::temp_dir().join(format!("cached-loop-{}", rand::random::<u64>()));
    model
        .parameters()
        .save(&path, serde_json::to_value(config)?)?;
    let (params, metadata) = NamedParameters::load(&path)?;
    fs::remove_dir_all(path)?;
    let restored = RotaryDecoder::from_parameters(serde_json::from_value(metadata)?, params)?;
    let mut decoder = Decoder::new(&restored)?;
    assert_eq!(decoder.weights.layers.len(), config.layers);
    assert_eq!(
        decoder.steps.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        [0, 1, 2, 1, 2, 1, 2, 3]
    );
    let ids = [2, 9, 11, 15, 2, 6, 21, 30];
    for ends in [&[4, 7, 8][..], &[1, 2, 3, 8], &[8]] {
        decoder.reset();
        let mut start = 0;
        for &end in ends {
            let actual = decoder.append(&ids[start..end])?;
            let expected = reference(&model, &ids[..end])?;
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-5, "prefix={end} cached={a} graph={b}");
            }
            for (_, cache) in &decoder.steps {
                assert_eq!(cache.keys.len(), end * config.width);
                assert_eq!(cache.values.len(), end * config.width);
            }
            start = end;
        }
        assert!(decoder.append(&[0]).is_err());
    }
    Ok(())
}

fn small() -> RotaryDecoderConfig {
    RotaryDecoderConfig {
        vocab: 37,
        width: 16,
        heads: 4,
        hidden: 21,
        layers: 1,
        max_sequence: 13,
        ..RotaryDecoderConfig::RUST_126M
    }
}

#[test]
fn latent_cache_matches_full_graph_after_chunking_rewinds_and_forks() -> Result<()> {
    let ids = [3, 21, 5, 7, 9, 2, 10, 6];
    for rank in [1, 7, 16] {
        let config = RotaryDecoderConfig {
            heads: 2,
            ..small()
        };
        let model = RotaryDecoder::new_with_projection(config, KvProjection::Latent(rank), 42)?;
        let mut decoder = Decoder::new(&model)?;
        close(
            &decoder.prefill_chunked(&ids, 3)?,
            &reference(&model, &ids)?,
        );
        assert_eq!(
            decoder.cache_bytes(),
            (rank + 4) * ids.len() * size_of::<f32>()
        );
        let mut fork = decoder.fork();
        assert_eq!(fork.cache_bytes(), 0);
        close(&fork.append(&ids)?, &reference(&model, &ids)?);
        close(&decoder.prefill(&ids[..4])?, &reference(&model, &ids[..4])?);
        assert_eq!(decoder.reused_tokens(), 3);
        let other = [3, 21, 5, 1, 11, 12];
        close(&decoder.prefill(&other)?, &reference(&model, &other)?);
        assert_eq!(decoder.reused_tokens(), 3);
        assert_eq!(
            decoder.cache_bytes(),
            (rank + 4) * other.len() * size_of::<f32>()
        );
        decoder.reset();
        assert_eq!(decoder.cache_bytes(), 0);
    }
    Ok(())
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-5, "cached={a} reference={b}");
    }
}

#[test]
fn window_matches_one_layer_graph_on_visible_suffix() -> Result<()> {
    // With one layer and relative RoPE, removing the invisible prefix and
    // restarting all positions together leaves the final logits unchanged.
    let config = small();
    let model = RotaryDecoder::new(config, 17)?;
    let tokens = [6, 2, 1, 16, 22, 34, 5, 4, 1, 3, 7, 21, 17];
    for window in [1, 3, 11, 13, 17] {
        let mut decoder = Decoder::with_windows(&model, &[Some(window)])?;
        let mut begin = 0;
        for end in [3usize, 7, 8, 13] {
            let logits = decoder.append(&tokens[begin..end])?;
            let suffix = &tokens[end.saturating_sub(window)..end];
            close(&logits, &reference(&model, suffix)?);
            assert_eq!(decoder.cache_bytes(), 8 * config.width * suffix.len());
            begin = end;
        }
        assert_eq!(decoder.cache_bytes(), decoder.allocated_cache_bytes());
        decoder.reset();
        assert_eq!(decoder.cache_bytes(), 0);
    }
    Ok(())
}

#[test]
fn hybrid_rewind_after_ring_overwrite_and_invalid_append() -> Result<()> {
    let config = RotaryDecoderConfig {
        layers: 2,
        layer_loop: Some(tnsr_nn::LayerLoop {
            start: 0,
            end: 2,
            repeats: 2,
        }),
        ..small()
    };
    let model = RotaryDecoder::new(config, 123)?;
    let windows = [Some(1), Some(3), None, Some(5)];
    let mut decoder = Decoder::with_windows(&model, &windows)?;
    let prefix = [2, 5, 3, 7, 31, 22];
    let fresh = |suffix: &[u32]| {
        Decoder::with_windows(&model, &windows)?.append(&[prefix.as_slice(), suffix].concat())
    };
    let first = decoder.prefill(&prefix)?;
    assert_eq!(decoder.cache_bytes(), (1 + 3 + 6 + 5) * config.width * 8);
    close(&decoder.prefill(&prefix)?, &first);
    for branch in [[3, 1, 11], [9, 7, 12], [1, 4, 8]] {
        close(&decoder.prefill(&prefix)?, &first);
        assert!(decoder.append(&[37]).is_err());
        assert!(decoder.append(&[0; 8]).is_err());
        assert!(decoder.append(&[]).is_err());
        decoder.append(&branch[..2])?;
        close(&decoder.append(&branch[2..])?, &fresh(&branch)?);
        assert_eq!(decoder.cache_bytes(), (1 + 3 + 9 + 5) * config.width * 8);
    }
    Ok(())
}

fn grouped(model: &RotaryDecoder, kv_heads: usize) -> Result<(NamedParameters, RotaryDecoder)> {
    let mut compact = NamedParameters::default();
    let mut expanded = NamedParameters::default();
    let c = model.config();
    let w = c.width;
    let d = w / c.heads;
    for (name, p) in model.parameters().iter() {
        let src = p.parameter.values()?;
        let shape = p.parameter.shape().clone();
        let add = |dest: &mut NamedParameters, data, shape| {
            dest.insert(name.to_owned(), data, shape, p.group.clone())
        };
        if name.ends_with(".qkv.weight") {
            let mut full = src[..w * w].to_vec();
            let mut small = full.clone();
            for block in src[w * w..].chunks_exact(w * w) {
                small.extend_from_slice(&block[..kv_heads * d * w]);
                for head in block.chunks_exact(d * w).take(kv_heads) {
                    for _ in 0..c.heads / kv_heads {
                        full.extend_from_slice(head);
                    }
                }
            }
            add(&mut compact, small, vec![w + 2 * kv_heads * d, w])?;
            add(&mut expanded, full, shape)?;
        } else {
            add(&mut compact, src.clone(), shape.clone())?;
            add(&mut expanded, src, shape)?;
        }
    }
    Ok((compact, RotaryDecoder::from_parameters(c, expanded)?))
}

#[test]
fn grouped_cache_matches_expanded_graph_and_compacts_storage() -> Result<()> {
    let config = RotaryDecoderConfig {
        layers: 2,
        ..small()
    };
    let model = RotaryDecoder::new(config, 1219)?;
    let tokens = [6, 1, 12, 7, 22, 4, 11, 5];
    for kv_heads in [1, 2, 4] {
        let (params, expanded) = grouped(&model, kv_heads)?;
        let mut decoder = Decoder::from_grouped_parameters(config, &params, kv_heads, &[None; 2])?;
        decoder.prefill(&tokens[..5])?;
        close(
            &decoder.append(&tokens[5..])?,
            &reference(&expanded, &tokens)?,
        );
        let bytes = 8 * config.width * tokens.len() * config.layers * kv_heads / config.heads;
        assert_eq!(decoder.cache_bytes(), bytes);
        assert_eq!(decoder.allocated_cache_bytes(), bytes);
        let windows = [Some(3), None];
        let mut hybrid = Decoder::from_grouped_parameters(config, &params, kv_heads, &windows)?;
        let mut full = Decoder::with_windows(&expanded, &windows)?;
        close(&hybrid.prefill(&tokens)?, &full.append(&tokens)?);
        assert_eq!(
            hybrid.cache_bytes() * (config.heads / kv_heads),
            full.cache_bytes()
        );
    }
    Ok(())
}

#[test]
fn reject_invalid_windows_and_mismatched_qkv() -> Result<()> {
    let c = small();
    let model = RotaryDecoder::new(c, 2)?;
    assert!(Decoder::with_windows(&model, &[]).is_err());
    assert!(Decoder::with_windows(&model, &[Some(0)]).is_err());
    assert!(Decoder::with_windows(&model, &[None; 2]).is_err());
    for kv_heads in [0, 1, 2, 3, 5] {
        assert!(
            Decoder::from_grouped_parameters(c, model.parameters(), kv_heads, &[None]).is_err()
        );
    }
    Ok(())
}

#[test]
fn chunking_forks_and_exact_prefix_reuse_are_independent() -> Result<()> {
    let config = RotaryDecoderConfig {
        layers: 2,
        layer_loop: Some(tnsr_nn::LayerLoop {
            start: 0,
            end: 2,
            repeats: 2,
        }),
        ..small()
    };
    let model = RotaryDecoder::new_grouped(config, 2, 42)?;
    for windows in [[None; 4], [Some(3), None, Some(5), None]] {
        let mut original = Decoder::with_windows(&model, &windows)?;
        let prompt = [1, 2, 3, 4, 5, 6];
        let expected = original.prefill(&prompt)?;
        for chunk in 1..=7 {
            let mut fork = original.fork();
            assert!(Arc::ptr_eq(&original.weights, &fork.weights));
            assert_eq!((fork.position(), fork.allocated_cache_bytes()), (0, 0));
            assert_eq!(fork.prefill_chunked(&prompt, chunk)?, expected);
            assert_eq!(fork.reused_tokens(), 0);
            assert!(fork.prefill_chunked(&prompt, 0).is_err());
            assert!(fork.prefill_chunked(&[1, 2, 3, u32::MAX], chunk).is_err());
            assert_eq!(fork.position(), prompt.len());
            assert_eq!(fork.prefill_chunked(&prompt, chunk)?, expected);
            assert_eq!(fork.reused_tokens(), prompt.len());
            let extended = [1, 2, 3, 4, 5, 6, 7];
            assert_eq!(
                fork.prefill_chunked(&extended, chunk)?,
                original.fork().append(&extended)?
            );
            assert_eq!(fork.reused_tokens(), prompt.len());
            fork.append(&[0, 1])?;
            let changed = [1, 2, 3, 4, 8, 5];
            assert_eq!(
                fork.prefill_chunked(&changed, chunk)?,
                original.fork().append(&changed)?
            );
            assert_eq!(
                fork.reused_tokens(),
                if windows[0].is_none() { 4 } else { 0 }
            );
            assert_eq!(
                fork.prefill(&changed[..4])?,
                original.fork().append(&changed[..4])?
            );
            assert_eq!(
                fork.reused_tokens(),
                if windows[0].is_none() { 3 } else { 0 }
            );
            assert_eq!(original.position(), prompt.len());
        }
    }
    Ok(())
}

struct TestMatrix {
    shape: [usize; 2],
    data: Vec<f32>,
}

impl Matrix for TestMatrix {
    fn shape(&self) -> [usize; 2] {
        self.shape
    }
    fn row(&self, index: usize) -> Result<Vec<f32>> {
        let width = self.shape[1];
        Ok(self.data[index * width..(index + 1) * width].to_vec())
    }
}

#[test]
fn row_backed_grouped_decoder_matches_packed_output_and_biases() -> Result<()> {
    use std::collections::BTreeMap;
    let c = small();
    let model = RotaryDecoder::new_grouped(c, 2, 37)?;
    let params = model.parameters();
    let mut matrices: BTreeMap<String, Arc<dyn Matrix>> = BTreeMap::new();
    let mut vectors = BTreeMap::new();
    for (name, entry) in params.iter() {
        let data = entry.parameter.values()?;
        match entry.parameter.shape().as_slice() {
            &[rows, width] => {
                matrices.insert(
                    name.to_owned(),
                    Arc::new(TestMatrix {
                        shape: [rows, width],
                        data,
                    }),
                );
            }
            [_] => {
                vectors.insert(name.to_owned(), data);
            }
            _ => unreachable!(),
        }
    }
    let prompt = [4, 1, 3, 5];
    let mut rows = Decoder::from_matrices(c, 2, matrices.clone(), vectors.clone())?;
    let tied = Decoder::new(&model)?.prefill(&prompt)?;
    close(&rows.prefill(&prompt)?, &tied);
    let mut output = params.get("token.weight", &[c.vocab, c.width])?.values()?;
    output.reverse();
    let biases = vec![vec![0.5; c.width * 2]];
    let mut dense = Decoder::from_projections(c, params, 2, &[None], Some(&output), Some(&biases))?;
    let result = dense.prefill(&prompt)?;
    assert_ne!(result, tied);
    vectors.insert("layer.0.qkv.bias".into(), biases[0].clone());
    matrices.insert(
        "output.weight".into(),
        Arc::new(TestMatrix {
            shape: [c.vocab, c.width],
            data: output,
        }),
    );
    let mut rows = Decoder::from_matrices(c, 2, matrices.clone(), vectors.clone())?;
    close(&rows.prefill_chunked(&prompt, 2)?, &result);
    close(&rows.append(&[6])?, &dense.append(&[6])?);
    assert!(Decoder::from_projections(c, params, 2, &[None], Some(&[1.]), None).is_err());
    assert!(
        Decoder::from_projections(c, params, 2, &[None], None, Some(&[vec![0.; c.width]])).is_err()
    );
    vectors.insert("other.bias".into(), vec![]);
    assert!(Decoder::from_matrices(c, 2, matrices.clone(), vectors.clone()).is_err());
    vectors.remove("other.bias");
    // A corrupt output row fails after populating all attention layers.
    matrices.insert(
        "output.weight".into(),
        Arc::new(TestMatrix {
            shape: [c.vocab, c.width],
            data: vec![f32::NAN; c.width * c.vocab],
        }),
    );
    let mut invalid = Decoder::from_matrices(c, 2, matrices, vectors)?;
    assert!(invalid.prefill(&prompt).is_err());
    assert_eq!((invalid.cache_bytes(), invalid.position()), (0, 0));
    Ok(())
}

#[test]
fn narrow_attention_keeps_the_residual_width_in_cached_decoding() -> Result<()> {
    let config = RotaryDecoderConfig {
        head_dim: Some(2),
        ..small()
    };
    let tokens = [3, 2, 17, 4, 9];
    for kv in [1, 2, 4] {
        let model = RotaryDecoder::new_grouped(config, kv, 97)?;
        let mut decoder = Decoder::with_windows(&model, &[None])?;
        decoder.prefill(&tokens[..2])?;
        close(&decoder.append(&tokens[2..])?, &reference(&model, &tokens)?);
        assert_eq!(
            decoder.cache_bytes(),
            8 * config.head_width() * kv * tokens.len()
        );
    }
    Ok(())
}

#[test]
fn latent_window_keeps_only_the_suffix_at_the_16k_limit() -> Result<()> {
    let config = RotaryDecoderConfig {
        heads: 2,
        max_sequence: 16384,
        ..small()
    };
    let model = RotaryDecoder::new_with_projection(config, KvProjection::Latent(7), 28)?;
    let mut decoder = Decoder::with_windows(&model, &[Some(5)])?;
    let tokens = (0..16384u32).map(|n| (11 * n + 3) % 37).collect::<Vec<_>>();
    // At one layer only the last window can affect the last logits. Rotating
    // all positions by a common offset leaves the attention scores unchanged.
    let logits = decoder.prefill_chunked(&tokens, 113)?;
    close(&logits, &reference(&model, &tokens[tokens.len() - 5..])?);
    assert_eq!(decoder.cache_bytes(), 5 * (7 + 4) * size_of::<f32>());
    assert!(decoder.append(&[0]).is_err());
    let branch = [4, 7, 11, 10, 2];
    close(&decoder.prefill(&branch)?, &reference(&model, &branch)?);
    assert_eq!(decoder.reused_tokens(), 0);
    Ok(())
}
