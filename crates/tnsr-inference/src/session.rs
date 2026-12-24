//! One autoregressive request. Architecture-specific state stays in the decoder.
use crate::Decoder;
use anyhow::{Result, ensure};
use tnsr_core::Backend;
use tnsr_nn::{Gpt, GptDecoder};

/// A single, bounded token stream. Both operations return one vocabulary row
/// of raw next-token logits. No sampling policy or implicit eviction is applied.
///
/// Empty chunks, invalid IDs and context overflow fail without consuming tokens.
/// After an execution error, start a fresh prompt with [TokenSession::prefill].
pub trait TokenSession {
    /// Number of consumed tokens, independent of any sliding attention window.
    fn position(&self) -> usize;
    /// Maximum number of tokens the session can consume from the start.
    fn capacity(&self) -> usize;
    /// Number of logits returned by each successful call.
    fn vocab_size(&self) -> usize;
    /// Replace any prior context.
    fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>>;
    /// Continue this request with one or more tokens.
    fn append(&mut self, tokens: &[u32]) -> Result<Vec<f32>>;
}

pub(super) fn validate_prompt(session: &dyn TokenSession, prompt: &[u32]) -> Result<()> {
    ensure!(
        !prompt.is_empty()
            && prompt.len() <= session.capacity()
            && prompt
                .iter()
                .all(|&id| (id as usize) < session.vocab_size()),
        "invalid session prompt"
    );
    Ok(())
}

impl TokenSession for Decoder {
    fn position(&self) -> usize {
        self.position
    }
    fn capacity(&self) -> usize {
        self.config.max_sequence
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab
    }
    fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        Decoder::prefill(self, prompt)
    }
    fn append(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Decoder::append(self, tokens)
    }
}

/// Learned-position GPT adapter. Keeps the original decoder's model revision
/// checks and absolute-position semantics. Each prompt starts at position zero.
pub struct GptSession {
    decoder: GptDecoder,
    vocab: usize,
}

impl GptSession {
    pub fn new(model: &Gpt, backend: Backend, capacity: usize) -> Result<Self> {
        Ok(Self {
            decoder: model.decoder_with_capacity(backend, 1, capacity)?,
            vocab: model.config().vocab_size,
        })
    }
}

impl TokenSession for GptSession {
    fn position(&self) -> usize {
        self.decoder.len()
    }
    fn capacity(&self) -> usize {
        self.decoder.capacity()
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        validate_prompt(self, prompt)?;
        self.decoder.reset()?;
        self.append(prompt)
    }
    fn append(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            tokens.len() <= self.capacity() - self.position(),
            "session context full"
        );
        let ids: Vec<_> = tokens.iter().map(|&id| id as usize).collect();
        let logits = self.decoder.decode(&ids)?;
        Ok(logits[logits.len() - self.vocab..].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tnsr_nn::{GptConfig, RotaryDecoder, RotaryDecoderConfig};

    fn check(session: &mut dyn TokenSession, expected: &[f32]) -> Result<()> {
        let first = session.prefill(&[2, 1])?;
        assert_eq!(first.len(), session.vocab_size());
        assert_eq!(session.position(), 2);
        for invalid in [&[][..], &[u32::MAX], &[0; 5]] {
            assert!(session.prefill(invalid).is_err());
            assert!(session.append(invalid).is_err());
            assert_eq!(session.position(), 2);
        }
        let actual = session.append(&[3, 0])?;
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5);
        }
        assert_eq!(session.position(), session.capacity());
        assert!(session.append(&[1]).is_err());
        assert_eq!(first, session.prefill(&[2, 1])?);
        Ok(())
    }

    #[test]
    fn same_stream_contract_for_learned_and_rotary_positions() -> Result<()> {
        let model = Gpt::new(GptConfig {
            vocab_size: 13,
            max_sequence_length: 6,
            embed_dim: 8,
            num_heads: 2,
            feed_forward_dim: 16,
            num_layers: 1,
            layer_norm_epsilon: 1e-5,
        });
        let logits = model.decoder(Backend::Cpu, 1)?.decode(&[2, 1, 3, 0])?;
        check(
            &mut GptSession::new(&model, Backend::Cpu, 4)?,
            &logits[logits.len() - model.config().vocab_size..],
        )?;
        let model = RotaryDecoder::new(
            RotaryDecoderConfig {
                vocab: 13,
                width: 8,
                heads: 2,
                hidden: 16,
                layers: 1,
                max_sequence: 4,
                ..RotaryDecoderConfig::RUST_126M
            },
            17,
        )?;
        let expected = Decoder::new(&model)?.prefill(&[2, 1, 3, 0])?;
        check(&mut Decoder::new(&model)?, &expected)
    }
}
