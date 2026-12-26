//! Bind the same weighted training objective in the trainer and capacity probe.
use super::{ActivationPolicy, Decoder};
use anyhow::{Context, Result, ensure};
use std::num::NonZeroUsize;
use tnsr_core::{
    graph::{CheckpointStats, TensorGraph, WithGrad},
    tensor::{IndexInputs, IndexTensor, TensorExpr, ValueDType},
};

// IndexTensor inputs use static names. Bound the size of the unrolled graph.
const NAMES: [&str; 16] = [
    "targets_0",
    "targets_1",
    "targets_2",
    "targets_3",
    "targets_4",
    "targets_5",
    "targets_6",
    "targets_7",
    "targets_8",
    "targets_9",
    "targets_10",
    "targets_11",
    "targets_12",
    "targets_13",
    "targets_14",
    "targets_15",
];

/// Shape and target feeds for one decoder execution. Chunking splits only the
/// vocabulary projection. The attention window and loss denominator are unchanged.
#[derive(Clone, Copy, Debug)]
pub struct LossLayout {
    shape: [usize; 2],
    positions: usize,
    chunk: usize,
}

impl LossLayout {
    /// Use the dense path for buckets that already fit within one chunk.
    pub fn new(rows: usize, sequence: usize, chunk: Option<NonZeroUsize>) -> Result<Self> {
        let positions = rows.checked_mul(sequence).context("loss size overflow")?;
        ensure!(positions > 0, "empty loss shape");
        let chunk = chunk.map_or(positions, NonZeroUsize::get);
        ensure!(
            positions.div_ceil(chunk) <= NAMES.len(),
            "increase --logit-chunk-size to use at most {} chunks per microbatch",
            NAMES.len()
        );
        Ok(Self {
            shape: [rows, sequence],
            positions,
            chunk,
        })
    }

    pub fn weighted_loss(self, model: &Decoder, precision: ValueDType) -> Result<TensorExpr<f32>> {
        let tokens = IndexTensor::input("tokens", self.shape.to_vec());
        let weights = TensorExpr::input("weights", self.shape.to_vec());
        if self.chunk >= self.positions {
            return model.weighted_loss(
                tokens,
                IndexTensor::input("targets", self.shape.to_vec()),
                weights,
                precision,
            );
        }
        let targets = (0..self.positions)
            .step_by(self.chunk)
            .zip(NAMES)
            .map(|(offset, name)| {
                IndexTensor::input(name, vec![self.chunk.min(self.positions - offset)])
            })
            .collect::<Vec<_>>();
        model.chunked_weighted_loss(tokens, &targets, weights, precision)
    }

    /// Replay each split projection alongside the requested decoder activations.
    pub fn checkpoint(
        self,
        policy: ActivationPolicy,
        model: &Decoder,
        graph: TensorGraph<f32, WithGrad>,
        streaming: bool,
    ) -> Result<(TensorGraph<f32, WithGrad>, CheckpointStats)> {
        if self.chunk < self.positions {
            policy.apply_with_logits(model, graph, streaming)
        } else {
            policy.apply(model, graph, streaming)
        }
    }

    pub fn indices(self, tokens: Vec<u32>, targets: Vec<u32>) -> Result<IndexInputs> {
        ensure!(
            tokens.len() == self.positions && targets.len() == self.positions,
            "token or target count differs from loss layout"
        );
        let mut indices = IndexInputs::from([("tokens".into(), tokens)]);
        if self.chunk >= self.positions {
            indices.insert("targets".into(), targets);
        } else {
            for (values, name) in targets.chunks(self.chunk).zip(NAMES) {
                indices.insert(name.into(), values.to_vec());
            }
        }
        Ok(indices)
    }
}

#[test]
fn target_chunks_cross_lanes_and_keep_the_tail() -> Result<()> {
    let chunk = NonZeroUsize::new(4);
    let layout = LossLayout::new(2, 5, chunk)?;
    let feeds = layout.indices(vec![0; 10], (0..10).collect())?;
    assert_eq!(feeds["targets_0"], [0, 1, 2, 3]);
    assert_eq!(feeds["targets_1"], [4, 5, 6, 7]);
    assert_eq!(feeds["targets_2"], [8, 9]);
    assert_eq!(feeds.len(), 4);
    assert!(layout.indices(vec![0; 10], vec![0; 9]).is_err());
    let dense = LossLayout::new(1, 4, chunk)?;
    assert_eq!(dense.indices(vec![0; 4], vec![5; 4])?["targets"], [5; 4]);
    assert!(LossLayout::new(1, 65, chunk).is_err());
    assert!(LossLayout::new(usize::MAX, 2, None).is_err());
    Ok(())
}
