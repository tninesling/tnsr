//! Shape-stable segment staging for one optimizer update or validation group.
use super::dataset::{PAD, Row};
use anyhow::{Result, ensure};
use std::num::NonZeroUsize;

const FIM_PREFIX: u32 = 261;

pub(super) struct Microbatch {
    pub tokens: Vec<u32>,
    pub targets: Vec<u32>,
    pub weights: Vec<f32>,
    pub infill: bool,
    pub supervised: u64,
    sequence: usize,
}

impl Microbatch {
    /// Required positions across all lanes, including unsupervised prompt tokens.
    pub fn max_len(&self) -> usize {
        self.tokens
            .chunks_exact(self.sequence)
            .filter_map(|lane| lane.iter().rposition(|&token| token != PAD))
            .max()
            .map_or(0, |index| index + 1)
    }

    /// Remove only right padding. Keep each segment in its own attention lane.
    pub fn shorten(&mut self, sequence: usize) -> Result<()> {
        ensure!(
            sequence > 0 && sequence <= self.sequence,
            "invalid microbatch sequence"
        );
        if sequence == self.sequence {
            return Ok(());
        }
        ensure!(
            sequence >= self.max_len(),
            "microbatch would truncate a segment"
        );
        let rows = self.tokens.len() / self.sequence;
        for lane in 1..rows {
            let start = lane * self.sequence;
            let src = start..start + sequence;
            let dest = lane * sequence;
            self.tokens.copy_within(src.clone(), dest);
            self.targets.copy_within(src.clone(), dest);
            self.weights.copy_within(src, dest);
        }
        self.tokens.truncate(rows * sequence);
        self.targets.truncate(rows * sequence);
        self.weights.truncate(rows * sequence);
        self.sequence = sequence;
        Ok(())
    }
}

/// Rows are validated by the dataset reader. Each segment starts at position
/// zero. Use the same target denominator across all launches. Flush at an
/// objective change to keep the graph's scalar loss attributable to one group.
pub(super) fn microbatches(
    rows: &[Row],
    width: NonZeroUsize,
    total: u64,
) -> impl Iterator<Item = Microbatch> + '_ {
    let mut segments = rows
        .iter()
        .flat_map(move |row| row.segments(total))
        .map(|(tokens, targets, weights)| {
            let infill = tokens.contains(&FIM_PREFIX);
            (tokens, targets, weights, infill)
        })
        .peekable();
    std::iter::from_fn(move || {
        let (mut tokens, mut targets, mut weights, infill) = segments.next()?;
        let sequence = tokens.len();
        let size = width.get() * sequence;
        if width.get() > 1 {
            tokens.reserve_exact(size - sequence);
            targets.reserve_exact(size - sequence);
            weights.reserve_exact(size - sequence);
        }
        for _ in 1..width.get() {
            let Some((input, labels, mask, _)) = segments.next_if(|item| item.3 == infill) else {
                break;
            };
            tokens.extend(input);
            targets.extend(labels);
            weights.extend(mask);
        }
        let supervised = weights.iter().filter(|&&x| x > 0.).count() as u64;
        tokens.resize(size, PAD);
        targets.resize(size, PAD);
        weights.resize(size, 0.);
        Some(Microbatch {
            tokens,
            targets,
            weights,
            infill,
            supervised,
            sequence,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::Metrics;
    use std::collections::HashMap;
    use tnsr::{
        Executor, SimpleExecutor,
        graph::{GradientOptions, TensorGraph},
        nn::RotaryDecoderConfig,
        tensor::{IndexTensor, TensorExpr, ValueDType},
    };
    use tnsr_lm::Decoder;

    fn rows() -> Result<Vec<Row>> {
        let fixtures = include_str!("../../integrations/rust_agent/fixtures/rows.jsonl");
        let infill = r#"{"version":1,"id":"infill","starts":[0],
            "tokens":[257,261,99,258,256,256,256,256,256],"loss_mask":[0,1,1,0,0,0,0,0]}"#;
        Ok(fixtures
            .lines()
            .chain([infill])
            .map(serde_json::from_str)
            .collect::<serde_json::Result<_>>()?)
    }

    #[test]
    fn staged_segments_preserve_order_and_zero_pad_each_tail() -> Result<()> {
        let rows = rows()?;
        let [first, second, third]: [Microbatch; 3] =
            microbatches(&rows, NonZeroUsize::new(2).unwrap(), 10)
                .collect::<Vec<_>>()
                .try_into()
                .ok()
                .unwrap();
        assert_eq!(first.supervised, 6);
        assert_eq!(first.max_len(), 4);
        assert_eq!(&first.tokens[8..11], &[257, 97, PAD]);
        assert_eq!(second.supervised, 2);
        assert!(!second.infill);
        assert_eq!(&second.tokens[..4], &[257, 265, 98, PAD]);
        assert!(third.infill);
        assert_eq!(third.supervised, 2);
        for mut mb in [second, third] {
            assert_eq!(mb.max_len(), 3);
            assert!(mb.shorten(2).is_err());
            assert!(mb.shorten(9).is_err());
            assert_eq!(mb.tokens.len(), 16);
            mb.shorten(3)?;
            assert_eq!(&mb.weights, &[0., 0.1, 0.1, 0., 0., 0.]);
            assert_eq!(&mb.tokens[3..], &[PAD; 3]);
            assert_eq!(&mb.targets[2..], &[258, PAD, PAD, PAD]);
        }
        Ok(())
    }

    // Host-side planner inspection only. A leading dimension larger than one
    // must still permit streaming local and global attention.
    #[cfg(feature = "cuda")]
    #[test]
    fn batched_hybrid_attention_plan_is_recognized_on_host() -> Result<()> {
        use crate::optimizer::ExecutionOptions;
        use tnsr::ptx::mixed::{estimate_fp8_training_with_cache, inspect_training_patterns};
        let config = tnsr_lm::ModelConfig {
            base: RotaryDecoderConfig {
                vocab: 320,
                width: 128,
                heads: 2,
                hidden: 256,
                max_sequence: 128,
                layers: 2,
                ..RotaryDecoderConfig::RUST_126M
            },
            attention: tnsr_lm::Attention {
                window: Some(64),
                global_every: Some(2),
                kv_heads: None,
            },
        };
        let model = Decoder::new(config, 42)?;
        let input = |name| IndexTensor::input(name, vec![3, 128]);
        let loss = model.weighted_loss(
            input("tokens"),
            input("targets"),
            TensorExpr::input("weights", vec![3, 128]),
            ValueDType::BF16,
        )?;
        let mut graph = TensorGraph::new();
        let root = graph.add_expr(&loss, false);
        let graph = graph.with_gradients_with_options(
            root,
            GradientOptions {
                compact_softmax: true,
            },
        );
        let layers = model.config().effective_layers()?;
        let options = ExecutionOptions {
            native_fp8: true,
            fp8_weight_cache: true,
            autotune_matmuls: true,
            ..Default::default()
        };
        let mixed = options.mixed(layers);
        assert!(mixed.autotune_matmuls && mixed.native_fp8 && mixed.fp8_weight_cache);
        assert!(!mixed.autotune_softmax);
        let mut planned = inspect_training_patterns(&graph, mixed)?;
        planned.windows.sort_unstable();
        assert_eq!(planned.windows, [64, 128]);
        // QKV and output, three MLP projections per layer, then tied vocabulary.
        let count = 5 * layers + 1;
        for validation in [false, true] {
            let (fp8, bytes) =
                estimate_fp8_training_with_cache(&graph, validation, mixed.fp8_weight_cache)?;
            assert_eq!(fp8.forward, count);
            assert_eq!(fp8.input_gradient, count);
            assert_eq!(fp8.weight_gradient, count);
            assert!(fp8.weight_cache_bytes > 0 && bytes > fp8.weight_cache_bytes);
        }
        Ok(())
    }

    #[test]
    fn graph_loss_objectives_and_gradients_agree_across_widths() -> Result<()> {
        let rows = rows()?;
        let total = rows.iter().map(Row::targets).sum();
        let model = Decoder::new(
            RotaryDecoderConfig {
                vocab: 269,
                width: 8,
                heads: 2,
                hidden: 16,
                max_sequence: 8,
                layers: 1,
                ..RotaryDecoderConfig::RUST_126M
            },
            42,
        )?;
        let evaluate = |width, trim| -> Result<_> {
            let mut metrics = Metrics::default();
            let mut sums: HashMap<usize, Vec<f32>> = HashMap::new();
            for mut mb in microbatches(&rows, NonZeroUsize::new(width).unwrap(), total) {
                if trim {
                    mb.shorten(mb.max_len())?;
                }
                let positions = mb.tokens.len();
                let shape = vec![width, positions / width];
                let loss = model.weighted_loss(
                    IndexTensor::constant(mb.tokens, shape.clone())?,
                    IndexTensor::constant(mb.targets, shape.clone())?,
                    TensorExpr::constant(mb.weights, shape),
                    ValueDType::F32,
                )?;
                let mut graph = TensorGraph::new();
                let root = graph.add_expr(&loss, false);
                let graph = graph.with_gradients_with_options(
                    root,
                    GradientOptions {
                        compact_softmax: true,
                    },
                );
                let mut cpu = SimpleExecutor::new();
                cpu.execute(&graph, HashMap::new())?;
                metrics.add(
                    mb.infill,
                    positions,
                    mb.supervised,
                    cpu.get_value(root).unwrap()[0],
                    total,
                );
                for (id, grad) in cpu.get_gradients(&graph) {
                    let sum = sums.entry(id).or_insert_with(|| vec![0.; grad.len()]);
                    for (result, value) in sum.iter_mut().zip(grad) {
                        *result += value;
                    }
                }
            }
            Ok((metrics.record("train", 1, 0.), sums))
        };
        let (legacy, original) = evaluate(1, false)?;
        assert_eq!(legacy["positions"], 32);
        assert_eq!(legacy["causal_targets"], 8);
        assert_eq!(legacy["infill_targets"], 2);
        assert_eq!(original.len(), model.parameters().iter().count());
        for (width, trim, positions) in [(2, false, 48), (3, true, 21)] {
            let (record, gradients) = evaluate(width, trim)?;
            assert_eq!(record["positions"], positions);
            for key in ["loss", "causal_loss", "infill_loss"] {
                let delta = record[key].as_f64().unwrap() - legacy[key].as_f64().unwrap();
                assert!(delta.abs() < 1e-5, "{key}: {delta}");
            }
            for (id, expected) in &original {
                let actual = &gradients[id];
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-5, "parameter {id}: {a} vs {b}");
                }
            }
        }
        Ok(())
    }
}
