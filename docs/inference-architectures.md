# Extending tnsr-inference

For the implementation order, model formats and serving API, see the
[local inference and model I/O design](inference-and-model-io.md).

## Available today

[TokenSession](../crates/tnsr-inference/src/session.rs) lets one caller drive
a learned-position GPT or a rotary decoder. The caller supplies token IDs
and owns sampling. Each adapter owns its state and position rules.

| Model | Single request | Existing batch path | State |
| --- | --- | --- | --- |
| Learned-position GPT | `GptSession` with the selected backend | [GptDecoder](kv-cache.md) with equal-length lanes | Per-layer KV and learned absolute positions |
| Rotary decoder | `Decoder` on CPU | [CudaDecoder](../crates/tnsr-inference/src/cuda.rs) with independent prompt lengths | Rotated keys and values per logical depth, including repeated layers. Supports grouped KV heads and per-layer windows. |

`prefill` replaces the prompt. `append` advances by one or more tokens.
Both return the last position's raw logits. A bad token, empty chunk or
capacity overflow must leave the previous request usable. After an execution
failure, restart with a fresh prompt. Capacity bounds the total number of
tokens, even when the attention window is smaller.

This interface deliberately returns a host vector for a single request.
Keep the CUDA batch callback for rollouts. Wrapping every lane in a separate
session would lose batching and require each lane to transfer its logits.
Checkpoint readers, tokenizer selection and sampling stay outside the session.

## Which architecture to try next

1. **Add an independent output projection to the rotary decoder.** Use a
   tiny CPU fixture where the output weights differ from the embedding.
   Verify the exact named weights and dimensions before cache allocation.
   Compare last-position logits against a full forward pass, then tie the
   weights and verify agreement with the current decoder. This tests an
   additional checkpoint layout while keeping the execution model familiar.
2. **Try a recurrent decoder on CPU.** Keep a fixed-size hidden state per
   layer and implement the same token interface. Compare single-token,
   chunked and whole-prompt results. Track bytes of persistent state across
   prompt lengths to check that the interface imposes no KV allocation.
3. **Explore encoder and policy inference separately.** A Rust code encoder
   could consume a masked batch and return pooled vectors. The
   [Forty-Five actor and critic](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/forty_five/mod.rs) need typed
   observations, action scores and values. Prototype a batched forward API
   for these workloads, with shape validation, model revision checks and
   reusable execution plans. Keep game-specific input packing in the example.

## Acceptance checks

Run `cargo test -p tnsr-inference --no-default-features` for CPU coverage.
Every new token adapter should pass the shared session test as well as an
independent full-forward comparison. Test interleaved requests, replacement
prompts, boundaries, invalid IDs and stale parameters. Record maximum logit
error before comparing latency.

When the GPU is available, compare the same weights and token streams on
each supported backend. For batched execution, check mixed prompt lengths,
early completion and shared prefixes against independent requests. Report
prefill time, steady-state decode rate, peak device memory and transfer
volume separately. Keep CUDA support opt-in until parity is demonstrated.
