//! Training-only activation policy shared by CUDA probes and the trainer.
use super::Decoder;
use anyhow::{Result, ensure};
use std::num::NonZeroUsize;
use tnsr_core::graph::{CheckpointStats, TensorGraph, WithGrad};

#[derive(Clone, Copy, Debug, Default, clap::Args)]
pub struct ActivationPolicy {
    /// Recompute feed-forward intermediates during backward.
    #[arg(long, conflicts_with = "checkpoint_blocks")]
    pub checkpoint_ffn: bool,
    /// Keep residuals every N logical blocks. Preserve streaming attention by default.
    #[arg(long, value_name = "N")]
    pub checkpoint_blocks: Option<NonZeroUsize>,
    /// Recompute the attention region too. Requires a replay-aware streaming backend.
    #[arg(long, requires = "checkpoint_blocks")]
    pub replay_attention: bool,
}

impl ActivationPolicy {
    pub fn validate(self, depth: usize) -> Result<()> {
        ensure!(
            !self.replay_attention || self.checkpoint_blocks.is_some(),
            "attention replay requires block checkpointing"
        );
        if let Some(interval) = self.checkpoint_blocks {
            ensure!(
                !self.checkpoint_ffn,
                "choose one activation checkpoint policy"
            );
            ensure!(
                interval.get() <= depth,
                "checkpoint interval exceeds decoder depth"
            );
        }
        Ok(())
    }

    pub fn apply(
        self,
        model: &Decoder,
        graph: TensorGraph<f32, WithGrad>,
        streaming: bool,
    ) -> Result<(TensorGraph<f32, WithGrad>, CheckpointStats)> {
        self.validate(model.config().effective_layers()?)?;
        match self.checkpoint_blocks {
            Some(n) if streaming && !self.replay_attention => {
                model.checkpoint_streaming_blocks(graph, n.get())
            }
            Some(n) => model.checkpoint_blocks(graph, n.get()),
            None if self.checkpoint_ffn => model.checkpoint_ffn(graph),
            None => Ok((graph, CheckpointStats::default())),
        }
    }
}
