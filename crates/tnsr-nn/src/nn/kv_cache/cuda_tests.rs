use super::*;
use crate::ptx::F32;

#[test]
fn compiled_decode_reuses_length_and_bounds_workspace_independently_of_capacity() -> Result<()> {
    match crate::ptx::PtxExecutor::<F32>::try_new() {
        Ok(_) => (),
        Err(error)
            if std::env::var("TNSR_REQUIRE_CUDA").as_deref() != Ok("1")
                && error
                    .to_string()
                    .starts_with("Failed to initialize CUDA device 0") =>
        {
            return Ok(());
        }
        Err(error) => return Err(error),
    }
    let mut workspaces = Vec::new();
    for capacity in [70, 700] {
        let model = crate::nn::Gpt::new(crate::nn::GptConfig {
            vocab_size: 16,
            max_sequence_length: capacity,
            embed_dim: 8,
            num_heads: 2,
            feed_forward_dim: 16,
            num_layers: 2,
            layer_norm_epsilon: 1e-5,
        });
        let mut decoder = model.decoder(crate::Backend::Ptx, 2)?;
        decoder.decode(&[1, 2])?;
        decoder.decode(&[3, 4])?;
        decoder.reset()?;
        decoder.decode(&[5, 6])?;
        let DecoderBackend::Cuda(backend) = &decoder.backend else {
            unreachable!()
        };
        workspaces.push(backend.check_workspace());
    }
    assert_eq!(
        workspaces[0], workspaces[1],
        "attention workspace must not scale with context capacity"
    );
    Ok(())
}

#[test]
fn bf16_cache_and_prefill_use_compact_storage() -> Result<()> {
    match crate::ptx::PtxExecutor::<F32>::try_new() {
        Ok(_) => (),
        Err(error)
            if std::env::var("TNSR_REQUIRE_CUDA").as_deref() != Ok("1")
                && error
                    .to_string()
                    .starts_with("Failed to initialize CUDA device 0") =>
        {
            return Ok(());
        }
        Err(error) => return Err(error),
    }
    let model = crate::nn::Gpt::new(crate::nn::GptConfig {
        vocab_size: 16,
        max_sequence_length: 32,
        embed_dim: 64,
        num_heads: 2,
        feed_forward_dim: 64,
        num_layers: 2,
        layer_norm_epsilon: 1e-5,
    });
    let mut decoder = model.decoder_with_options(
        crate::Backend::Ptx,
        2,
        32,
        GptDecoderOptions {
            attention_precision: GptAttentionPrecision::Bf16,
            ..Default::default()
        },
    )?;
    decoder.decode(&[1; 32])?;
    let DecoderBackend::Cuda(backend) = &decoder.backend else {
        unreachable!()
    };

    backend.check_bf16_cache();
    Ok(())
}
