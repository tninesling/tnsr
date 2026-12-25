# From training checkpoints to local inference

**Status** — Implementation started from `codex/framework-1222` at `1afd4b3`.
New checkpoints use Safetensors. The [migration report](safetensors-migration.md)
records CPU and CUDA restart evidence and the outstanding retirement gates.
[Local model qualification](local-model-qualification.md) covers loading,
export, serving and measured CPU performance. The
[packed CUDA path](local-model-qualification.md#packed-qwen-on-cuda)
passed Qwen Q4_K_M generation, cache parity and an SDK tool round trip
on the RTX 4080.

## Decisions and order of work

| Milestone | Deliverable | Proof it works |
| --- | --- | --- |
| **1. Native training** | Import, export and resume our own models. Safetensors becomes the default for new checkpoints, including Forty-Five. | A cold restart reproduces the next update. All existing checkpoint families have migration tests. |
| **2. Retire the old archive** | Convert existing runs, verify them and remove all legacy code, including the converter. | An inventory accounts for every in-scope checkpoint. The migration guide records the last working converter commit. |
| **3. Open models** | Load Hugging Face bundles and GGUF through the same model interface. Export supported models from tnsr. | CPU parity on a small model, then a quantized coding model runs on the 16 GiB RTX 4080. |
| **4. Local serving** | OpenAI Chat Completions, streaming, function tools and model listing. | An unmodified client completes a chat and a tool round trip against a local base URL. |
| **5. Performance** | Optimize the workloads that measured worst. | Reproducible comparisons for local chat, shared repository prompts and parallel rollouts. |

**Next** — Complete the inventory cutover and verify each active run
before removing any legacy reader. Profile long-prompt prefill and decode
separately before changing the CUDA kernels.

These milestones separate training recovery from deployment. A model-only
export can initialize a run. Only a complete checkpoint with matching state can
resume one. GGUF is a deployment target. The public server speaks only the
OpenAI subset below. Ollama endpoints, the Responses API, multi-node serving
and running tools inside the server are outside this release.

## One model interface, two kinds of ownership

A checkpoint reader answers “what tensors are here?” An architecture adapter
answers “how do these tensors implement this model?” A backend chooses how to
store and execute them. Training and inference differ at that last step.

```mermaid
flowchart LR
    Train["Training step"] --> Snap["Detached snapshot"]
    Snap --> ST["Safetensors + run state"]
    ST --> Restore["Validate and restore"]
    Restore --> Train
    ST --> View["Read-only tensor views"]
    HF["HF bundle"] --> View
    GG["GGUF"] --> View
    View --> Bind["Bind model roles and validate shapes"]
    Bind --> Pack["Prepare CPU or CUDA weights"]
    Pack --> Engine["Inference engine"]
    Engine --> CLI["Local CLI and rollout worker"]
    Engine --> API["OpenAI-compatible server"]
    Bind --> Export["HF or GGUF export"]
```

Arrows show data flow. The Rust dependency direction is described below.
The server and the CLI assemble components. File formats never select a
different generation loop.

### Crate boundaries

| Owner | Responsibility and dependency rule |
| --- | --- |
| [`tnsr-core`](../crates/tnsr-core/src/parameters.rs) | Keep `NamedParameters`, shape checks, parameter identity and revision tracking. Remove its legacy disk codec at retirement. Keep core independent of files, Hub clients and HTTP. |
| [`tnsr-io`](../crates/tnsr-io/src/lib.rs) | Depend on core. Provide format readers and writers, validated host tensor views, named parameter import/export and atomic bundle I/O. Start with the Rust Safetensors library. Add GGUF as a separate module. No CUDA, model routing or optimizer policy. |
| [`tnsr-training`](../crates/tnsr-training/src/checkpoint.rs) and trainers | Own snapshot timing, restore policy and optimizer semantics. Use `tnsr-io` for storage. Applications own their state schemas and checks. |
| [`tnsr-nn`](../crates/tnsr-nn/src/nn/rotary_decoder.rs) and [`tnsr-lm`](../crates/tnsr-lm/src/lib.rs) | Own layers and decoder semantics. Put normalized decoder descriptions and role validation in `tnsr-lm`. Keep game-specific policy and value heads in their application. |
| [`tnsr-hf`](../crates/tnsr-hf/src/lib.rs) | Resolve local or pinned Hub files. Map HF config, tensor names, tokenizer and prompt templates using `tnsr-io` and `tnsr-lm`. Isolate network access behind an optional feature. |
| [`tnsr-inference`](../crates/tnsr-inference/src/lib.rs) | Bind validated views to execution plans, manage sessions, KV pages, scheduling and sampling. Accept a normalized model description from `tnsr-lm`. No dependency on the Hub or server. |
| [`tnsr-serve`](../crates/tnsr-serve/README.md) | Compose loaders and inference. Own the model registry, request admission, HTTP, cancellation and streaming. |
| [`tnsr-cuda-kernels`](../crates/tnsr-cuda-kernels/src/decoder/rotary.rs), `tnsr-tile`, `tnsr-ptx`, `tnsr-cuda` | Describe kernels in Tile IR, lower to PTX and launch in the existing backend. Keep checkpoint parsing and HTTP out of the backend. |

Use free functions or extension traits in `tnsr-io` for named parameter I/O.
An inherent method in core that calls back into `tnsr-io` would create a cycle.
Keep the CPU build runnable without CUDA. Avoid pulling HTTP and tokenizer
dependencies into training via the root facade.

### Shared contracts to settle before parallel work

The [dense codec](../crates/tnsr-io/src/codec.rs) and
[GGUF block views](../crates/tnsr-io/src/gguf.rs) share immutable backing
allocations. [ModelSpec and WeightBinding](../crates/tnsr-lm/src/binding.rs)
validate roles. `tnsr_hf::Model` owns prepared weights, tokenizer and revision.
The server currently translates generated tokens into events directly.
The table describes the longer-term interfaces.

| Contract | Invariant |
| --- | --- |
| `TensorView` | Logical shape, storage encoding, validated byte range and shared immutable owner. An owned buffer or read-only mapping outlives all views and outstanding transfers. Shape and byte counts use checked arithmetic. |
| `TensorSource` | Enumerate descriptors and look up views by stable name. Dense scalar types and block encodings are distinct. A block carries its logical element count, byte size and row layout. Validate each row. |
| `ModelSpec` and `WeightBinding` | Identify architecture, logical layers, attention, normalization, position encoding, output tying and the source slices for every weight role. Express joins, permutations, aliases and optional biases explicitly. Reject unknown semantics before allocating a device. |
| `PreparedModel` | Own immutable backend weights and their revision. Separate requests share these weights. Each request owns its sampling state and references to cache pages. A changed revision invalidates old plans and prefixes. |
| `GenerationEvent` | Carry request ID, deltas, completion reason, usage or error. The engine accepts cancellation. The protocol layer handles UTF-8 boundaries and tool-call framing. |

For instance, a dense BF16 weight may be promoted to FP32 when explicitly
imported for training. A quantized projection stays packed for inference.
Keep existing [mutable parameter storage](../crates/tnsr-core/src/tensor/storage.rs)
and its device synchronization rules. Never silently populate `NamedParameters`
with an expanded copy of a large quantized model.

## Open model compatibility

[Native post-training quantization](native-quantization.md) covers FP32,
Q8_0 and Q4_0 exports that retain the training model’s layer schedule and
attention windows for CPU inference. [CPU quantization-aware training](quantization-aware-training.md)
uses the same block rounding and mixed weight policy, with restartable
FP32 masters and an export parity check.

Keep the GGUF binary parser in `tnsr-io` and the mapping from GGUF keys
to decoder roles in a `tnsr-lm` adapter. Pass plain metadata and tensor
descriptors into that adapter. Prompt rendering and tokenization belong
at the request boundary. The server and CLI use the same tokenizer adapter
for embedded GGUF vocabulary data or an explicit tokenizer file. Refuse
an unsupported template or vocabulary mismatch before generating text.

Use a local path first. A separate fetch operation can pin the repository
revision, hashes and tokenizer files in a local cache. Loading a cached model
must work offline. No remote model code or implicit downloads during requests.

1. **Safetensors reference.** Start with [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/config.json).
   It uses a tied head, 30 layers, 9 query heads, 3 KV heads and width 576.
   Map the HF Q, K and V projections to the existing packed order. Check
   half-split RoPE, RMS epsilon, gate/up order and the tokenizer's special IDs.
   Compare the exact rendered prompt, token IDs, last-position logits and
   greedy continuation against an independent reference for the pinned weights.
2. **Coding target.** [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/blob/main/config.json)
   needs a separate output head and [Q/K/V biases](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py).
   First exercise these features on synthetic small dimensions. Then inspect
   the [Q4_K_M artifact](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/blob/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf)
   and record every actual tensor type. The filename describes a recipe.
   Dispatch by tensor type, including any higher-precision exceptions.
3. **GGUF.** Follow the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).
   Parse dimensions, alignment, architecture and tokenizer metadata. Normalize
   orientation and rotary conventions once. Implement a scalar block reference
   and fixed test vectors for each required encoding before optimizing it.
   Reject unsupported types with tensor name and encoding. Compare against
   llama.cpp using the same file and input IDs.
4. **Export.** Emit model-only Safetensors with the target architecture's
   names, configuration and tokenizer for supported HF models. For GGUF,
   export a dense reference first, then explicitly requested quantizations.
   Reopen each export with an independent reader. Score quantization error
   separately from runtime error on identical quantized bytes. Reject exports
   whose loop schedule, windows or other semantics the destination cannot
   express. Preserve the original full-precision checkpoint.

A native Safetensors checkpoint uses tnsr parameter names. An HF bundle also
needs the correct configuration, names and tokenizer. A GGUF weight file
does not establish that tnsr has the kernels to execute it. Report these as
distinct capabilities in model inspection output.

## Inference execution on a 16 GiB card

Keep the [single-request TokenSession contract](inference-architectures.md)
for CPU correctness tests. Preserve the [batched CUDA API](../crates/tnsr-inference/src/cuda.rs)
for scoring and rollouts. Today the rotary path processes one position at a
time, deduplicates identical prompts within a batch and returns full logits
to the host. The [device implementation](../crates/tnsr-cuda/src/ptx/rotary.rs)
uses FP32 weights and reserves cache for the full batch and context.

Implement improvements behind independent switches and measure each one.

1. **Fit the model.** Stream packed weights to the device. Add quantized matrix
   vector products for decode and matrix products for prefill. Keep a bounded
   scratch budget. Fail before loading if the requested precision, context
   and workspace cannot fit. Report the unsupported operation or missing bytes.
2. **Reduce latency.** Process prompt chunks in parallel with absolute position
   offsets and causal masking. Emit only required logit rows. Sample on device
   and transfer token IDs or selected log probabilities. Retain an explicit
   full-logits mode for qualification. Try CUDA Graph replay for stable shapes
   after profiling launch overhead.
3. **Share memory.** Allocate KV by page on demand. Each logical depth gets its
   own state, including repeated layers. Track physical page references and live
   token counts. Evict unused prefix pages first. Bound the queue and reject
   work that cannot fit even alone. Never evict an active request's pages.
4. **Reuse work.** Index completed prefix pages by model revision, adapter,
   tokenizer/template identity, position and attention policy, cache precision,
   isolation scope and exact token IDs. Share immutable pages. Recompute an
   incomplete tail or copy it before writing. Exact prompt hits need the final
   logits or a replay of the last token. Invalidate on reload. Only reuse
   across requests within the same trusted scope.
5. **Schedule fairly.** Admit new work between decode steps. Give active
   decodes a turn, then spend a bounded token budget on prompt chunks. Test
   starvation, branching, cancellation, eviction and draining during reload.
   Release references after queued GPU reads complete.

For dense attention, KV bytes per token equal
`2 × logical layers × KV heads × head dimension × bytes per scalar`.
For Qwen 7B with 28 layers, 4 KV heads and 128 features per head, FP16 KV
costs 56 KiB per token. One 8,192-token request needs 448 MiB. Eight full
32,768-token requests would need 14 GiB for KV alone. Paging helps short
or shared requests. It cannot make that worst case fit alongside the weights.
Include weights, pages, scratch, graph pools and a configurable safety reserve
in admission estimates. Verify against measured peaks.

## OpenAI-compatible serving contract

Bind to loopback by default. Start with one explicitly configured resident
model and a bounded queue. Model IDs resolve through the local registry.
Do not accept file paths, remote model URLs or executable tool definitions
as model identifiers. Keep prompts, generated text and tool arguments out of
default logs.

| Route | Initial contract |
| --- | --- |
| [`GET /v1/models`](https://developers.openai.com/api/reference/resources/models/methods/list/) | Return an OpenAI list envelope containing the available local model IDs. |
| [`POST /v1/chat/completions`](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) | One text choice. Support system, user, assistant and tool messages, a completion budget, temperature, top-p, stops, streaming and function tools. Reject unsupported behavior explicitly. |

- **Non-streaming.** Return the assistant message, stable ID, model, finish
  reason and token usage. Count tokens after rendering the model's chat
  template. Reject an overlong prompt before generation. Never truncate
  repository context silently.
- **Streaming.** Emit [Chat Completions SSE chunks](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events/)
  with a consistent ID, initial role, deltas and terminal finish reason,
  followed by `data: [DONE]`. Buffer incomplete UTF-8 and possible stop strings.
  Cancel on disconnect. Bound per-client buffering so a slow reader cannot
  retain GPU memory indefinitely.
- **Function tools.** Enable only for a qualified template and output parser.
  Start with one function call per turn and `tool_choice` auto or none.
  Supply a call ID, function name and JSON argument string. Stream argument
  fragments under a stable call index. End with `tool_calls` and accept the
  matching `tool_call_id` on the next turn. The client validates and executes
  the call. Reject unknown tools, unsupported options and malformed calls
  explicitly. Never turn partial arguments into a successful tool call.
- **Tests.** Use a deterministic fake engine for protocol tests and a real
  model for end-to-end tests. Include a split Unicode character, a stop
  crossing two chunks, a completion limit, invalid model, unsupported tools,
  queue saturation and cancellation. Verify streaming and non-streaming
  clients reconstruct the same content and tool arguments at greedy settings.

## Benchmark and handoff

The [single-request CUDA measurements](qwen-throughput.md) cover the
first row. The [SmolLM2 comparison](quantization-comparison.md) isolates
the effects of Q8_0 weight storage on CPU.

| Scenario | Comparison | Primary measures |
| --- | --- | --- |
| Single-user completion, 512 and 8,192 prompt tokens | llama.cpp, identical GGUF | Cold load, warm time to first token, prompt and decode tokens/s |
| Six requests sharing 12,000 tokens with 1,000 unique tokens each | SGLang, reuse on and off | Actual reused tokens, first-token p50/p95, peak VRAM |
| One, four and eight independent requests | vLLM | Aggregate and per-request throughput, tail latency, rejected requests |
| Multiple completions per prompt | Existing tnsr rollout worker | Verified completions/s, action log-probability error, host transfer bytes |

Freeze model and tokenizer hashes, engine versions, prompt IDs, generation
lengths, sampling, context limit, concurrency and cache warmth. Run an
untimed warmup, then repeated timed trials. Report sample count, median,
p95 and failures. Measure prefill and decode separately. If a competitor
requires a different quantization, put that result in a separate table with
quality results. Never present a memory estimate as a measured speedup.

Reference methods include [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md),
[PagedAttention](https://arxiv.org/abs/2309.06180) and
[RadixAttention](https://arxiv.org/abs/2312.07104). These are comparison
points. The implementation stays in Rust and uses the existing tnsr backends.

### Independent work once the contracts are tested

- **Storage team** owns the migration and its verification report. This is
  the release dependency. Keep compiler work out of the migration PRs.
- **Model team** can use in-memory tensor fixtures to test HF and GGUF mapping.
- **Execution team** can compare chunked prefill against the current decoder
  before quantized weights are available. Page allocation and scheduler tests
  can run on CPU with synthetic token sequences.
- **Server team** can exercise the HTTP contract against a fake engine. Wire
  real tools only after the template and parser pass a round trip.
- **Benchmark team** can freeze request traces and reporting before a GPU is
  free. Coordinate exclusive device tests with other training runs.

Keep the existing native inference and rollout entrypoints working during
the transition. Defer speculative decoding, cross-device sharding, automatic
training/inference memory exchange and new model families until measurements
justify them.
