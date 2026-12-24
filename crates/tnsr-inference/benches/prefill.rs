//! Deterministic CPU microbenchmark. No downloads or external checkpoint required.
use anyhow::{Result, ensure};
use std::time::Instant;
use tnsr_inference::Decoder;
use tnsr_nn::{RotaryDecoder, RotaryDecoderConfig};

fn main() -> Result<()> {
    let length: usize = std::env::var("PROMPT_LEN").map_or(Ok(512), |v| v.parse())?;
    ensure!(
        (8..=16384).contains(&length),
        "expected 8..=16384 prompt tokens"
    );
    let prefix = if length == 13000 {
        12000
    } else {
        length * 3 / 4
    };
    let config = RotaryDecoderConfig {
        width: 32,
        heads: 4,
        layers: 1,
        hidden: 64,
        vocab: 256,
        max_sequence: length + 1,
        ..RotaryDecoderConfig::RUST_126M
    };
    let model = RotaryDecoder::new_grouped(config, 2, 42)?;
    let decoder = Decoder::new(&model)?;
    let prompt = |lane: u32| {
        (0..length)
            .map(|i| if i < prefix { (i % 256) as u32 } else { lane })
            .collect::<Vec<_>>()
    };
    let mut reference = Vec::new();
    for (mode, chunk, reuse) in [
        ("full", length, false),
        ("chunked", 128, false),
        ("shared", 128, true),
    ] {
        let mut d = decoder.fork();
        d.prefill_chunked(&prompt(0), chunk)?;
        let mut durations = Vec::new();
        let mut decode = Vec::new();
        let mut skipped = 0;
        for lane in 1..=6 {
            let ids = prompt(lane);
            if !reuse {
                d.reset();
            }
            let now = Instant::now();
            let logits = d.prefill_chunked(&ids, chunk)?;
            durations.push(now.elapsed());
            skipped += d.reused_tokens();
            let now = Instant::now();
            let next = d.append(&[7])?;
            decode.push(now.elapsed());
            if mode == "full" {
                reference.push((logits, next));
            } else {
                ensure!(
                    reference[usize::try_from(lane - 1)?] == (logits, next),
                    "logits changed"
                );
            }
        }
        durations.sort_unstable();
        decode.sort_unstable();
        println!(
            "{mode} tokens={length} requests=6 reused={skipped} kv_bytes={} prefill_p50={:?} prefill_p95={:?} decode_p50={:?} decode_p95={:?}",
            d.cache_bytes(),
            durations[2],
            durations[5],
            decode[2],
            decode[5]
        );
    }
    Ok(())
}
