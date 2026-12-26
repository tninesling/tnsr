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

## RTX 4080 training probe

The 250M preset has 248,026,112 trainable parameters. Each run below
uses batch one, 64-dimensional heads, a 512-token local attention window,
BF16 matmuls, block replay, fused packed AdamW and 1,024-position logits.
Global layers occur every fourth block unless indicated. Throughput
counts all positions over updates 2–4, including the masked first quarter.
Peak pool usage comes from the CUDA allocator across all four steps. It
excludes the desktop and allocations outside the pool.

| Configuration | Positions/s | Pool high, MiB |
|---|---:|---:|
| 12K, initial allocator | 8,937 | 12,054 |
| 16K, initial allocator | 8,364 | 14,707 |
| 16K, initial allocator, global every sixth block | 9,148 | 14,707 |
| 16K, initial allocator, 8 query and KV heads, 210M parameters | 12,956 | 11,139 |
| 16K, compact V reads and updated allocator | 8,219 | 8,352 |

The paired full-width 16K runs agree on every printed loss (five decimal
places) and gradient norm (four). The device tests also check streaming
outputs and gradients, grouped reductions, BF16 buffer aliasing and
multi-update replay. The rates above are short samples without error bars.
The measurements combine three changes, so they cannot assign the full
benefit to any single one.

- Read the V projection directly when its strides prove the required layout.
- Reuse dead inputs of same-lane SwiGLU kernels after the last read.
- Limit the physical sizes of slots assigned to future-live values during
  prefix compaction. An earlier 8K trace showed about 1,997 MiB of payload
  holding 4,883 MiB of storage at one prefix. A small cast surviving into
  backward could keep an entire activation slot occupied.

Reproduce the updated baseline in an exclusive GPU turn.

```sh
cargo run --release --features cuda --example rotary_decoder_probe -- \
  16384 --model 250m --window 512 --global-every 4 \
  --checkpoint-blocks 1 --replay-attention --fused-packed-adamw \
  --logit-chunk-size 1024 --agent-loss --streaming-swiglu --steps 4
```
