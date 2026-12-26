# Multi-head latent attention for decoder training

Use `--mla-rank 128` or `--mla-rank 256` on a fresh decoder to train with a
shared compressed key/value representation. The option replaces the grouped
projection, so omit `--kv-heads`. Local windows, periodic global layers and
block replay work with either projection. For a separate attention-width
experiment, `--query-heads 8` retains the 250M preset's 64 features per head
while reducing the query and output projection width from 1024 to 512.

## What the graph computes

Each block receives an RMS-normalized residual of width W. H query heads
of width D give a projection width A = H × D. This implementation keeps
queries direct. It requires D divisible by four and a latent rank R in
1..=W.

1. A single `mla_down.weight` matrix of shape [A + D/2 + R, W] produces
   per-head queries, one shared positional key, and one latent per token.
2. Apply RoPE to the second half of each query and to the shared key.
   Broadcast the rotated key over heads. The first half of each query
   carries unrotated content.
3. RMS-normalize the latent using `mla_norm.weight` of length R. Project it
   with `mla_up.weight` of shape [3A/2, R] into content keys of width D/2
   and values of width D per head.
4. Concatenate content and positional keys. The existing scaled attention
   computes scores using the full D features and returns one D-wide context
   per query head. The output projection maps A back to W.

The training graph expands K and V for attention. Its peak memory depends on
activation lifetimes, recomputation and optimizer storage. A smaller rank may
reduce parameter memory while adding intermediate activations. Measure it
with the same sequence length, masks, loss chunk size and checkpoint policy.

## Capacity comparison

These counts keep the 250M preset's 18 layers and 2816-wide feed-forward
projections. Cache entries count scalar elements per position per layer.
The MLA cache column estimates the latent and one rotated positional key
that a future inference implementation could store.

| Variant | Parameters | Cache entries |
| --- | ---: | ---: |
| 16 query heads, 16 KV heads | 248,026,112 | 2,048 |
| 16 query heads, 4 KV heads | 219,714,560 | 512 |
| 8 query heads, 8 KV heads | 210,277,376 | 1,024 |
| 16 query heads, MLA rank 128 | 216,767,744 | 160 |
| 16 query heads, MLA rank 256 | 222,668,288 | 288 |

Native training checkpoints store `attention.mla_rank` and the three tensors
above in place of each packed QKV matrix. Loading validates every name and
shape. Cached decoding and the Hugging Face and GGUF exporters reject MLA
until those adapters implement this layout. Existing dense and grouped
configs omit the new field.

## Checks

This host-only probe builds a training plan with a weighted loss, chunked
logits and full block replay. Device execution and long-run stability need
separate measurements.

```sh
cargo run --release --features cuda --example rotary_decoder_probe -- \
  8192 --model 250m --mla-rank 128 --agent-loss --logit-chunk-size 1024 \
  --streaming-swiglu --checkpoint-blocks 1 --replay-attention \
  --fused-packed-adamw --plan-only
```

Run `cargo test -p tnsr-lm --lib latent` for parameter counts, archive
compatibility, numerical gradients and mixed-precision replay checks.
Run `cargo test -p tnsr-cuda --features cuda --lib elides_primal_and_replayed_squares`
for host-side streaming planner tests at 8192 and 16384 positions.
