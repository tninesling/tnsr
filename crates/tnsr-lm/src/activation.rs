//! Training-only activation policy shared by CUDA probes and the trainer.
use super::Decoder;
use anyhow::{Result, ensure};
use std::num::NonZeroUsize;
use tnsr_core::graph::{CheckpointStats, NodeIndex, TensorGraph, WithGrad};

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
    /// Label the decoder replay policy for the training log. Without decoder
    /// replay the only selected activations are split vocabulary projections.
    pub fn checkpoint_label(self) -> &'static str {
        if self.checkpoint_ffn {
            "checkpoint_ffn"
        } else if self.checkpoint_blocks.is_some() {
            "checkpoint_blocks"
        } else {
            "checkpoint_logits"
        }
    }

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
        self.apply_selected(model, graph, streaming, Vec::new())
    }

    /// Release each chunk's logits after cross entropy, recomputing them just
    /// before its backward pass. This shares one checkpoint schedule with any
    /// block or FFN replay. Use with [Decoder::chunked_weighted_loss].
    pub fn apply_with_logits(
        self,
        model: &Decoder,
        graph: TensorGraph<f32, WithGrad>,
        streaming: bool,
    ) -> Result<(TensorGraph<f32, WithGrad>, CheckpointStats)> {
        let logits = tnsr_nn::linear_logit_activations(&graph)?;
        self.apply_selected(model, graph, streaming, logits)
    }

    fn apply_selected(
        self,
        model: &Decoder,
        graph: TensorGraph<f32, WithGrad>,
        streaming: bool,
        selected: Vec<NodeIndex>,
    ) -> Result<(TensorGraph<f32, WithGrad>, CheckpointStats)> {
        self.validate(model.config().effective_layers()?)?;
        match self.checkpoint_blocks {
            Some(n) => model.replay_blocks(
                graph,
                n.get(),
                streaming && !self.replay_attention,
                selected,
            ),
            None if self.checkpoint_ffn => model.replay_ffn(graph, selected),
            None if !selected.is_empty() => graph.checkpoint_activations(&selected),
            None => Ok((graph, CheckpointStats::default())),
        }
    }
}
