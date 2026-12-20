# Cached decoder inference

This crate packs a rotary decoder for FP32, batch-one CPU inference.
Use one mutable `Decoder` per request stream. `prefill` starts a prompt,
`append` processes a suffix, and both return logits for the final token.
Calling `prefill` again with the same prompt rewinds to that prompt. If
a response overwrote part of the prefix in a ring, the decoder recomputes it.

`Decoder::new` uses full causal attention. With `Decoder::with_windows`,
supply one `Option<usize>` per logical layer in execution order, including
every pass through a shared block. For example, a four-layer decoder can
use `&[Some(512), Some(512), Some(512), None]`. Local layers attend to
the current token and at most 511 predecessors. The last layer sees the
whole prefix. Always use the attention pattern learned by the checkpoint.

For grouped query attention, `Decoder::from_grouped_parameters` accepts
compact QKV projections. Query heads in each contiguous group use the
same KV head and no expanded key or value matrix is allocated. The caller
must provide matching weights. A dense checkpoint does not automatically
become a grouped-query model.

The live cache cost in bytes for each logical layer is
`2 * 4 * kv_heads * head_dim * min(prefix_len, window)`. For full layers
the last factor is the entire prefix. Absolute RoPE positions and the
model's maximum sequence length are unchanged. `cache_bytes()` reports
the live total across layers and `allocated_cache_bytes()` counts reserved
storage, including capacity retained across resets. Both omit weights,
rotations, temporary projections and logits.

For 12 layers with 8 query heads of width 64 at an 8,192-token prefix,
the dense FP32 KV payload is 384 MiB per stream. Nine 512-token windows
and three global layers reduce it to 114 MiB. A model trained with two
KV heads and the same windows would use 28.5 MiB. These are payload
calculations, not training VRAM measurements.
