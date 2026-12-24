# Local Chat Completions

Use a qualified local model bundle. The server keeps one model and processes
a single generation at a time. It binds to loopback by default and has no
authentication. Run a separate instance per trust boundary. The decoder
may reuse a previous prompt prefix within the same instance.

```sh
cargo run --release --locked -p tnsr-serve -- --model /path/to/smol --id smol
```

For the Qwen2.5-Coder-7B-Instruct Q4_K_M GGUF, opt in to CUDA with
the build feature and runtime flag. The context includes prompt and
completion. CUDA errors stop startup. See the
[qualification checks](../../docs/local-model-qualification.md#packed-qwen-on-cuda)
for the memory budget, device measurements and SDK tool test.

```sh
cargo run --release --locked -p tnsr-serve --features cuda -- \
  --model /path/to/qwen.gguf --id coder --cuda --context 8192 --reserve-mib 1024
```

The example below uses the CPU command. For the CUDA command, set
`model="coder"`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
print(client.models.list().data)
for chunk in client.chat.completions.create(
    model="smol",
    messages=[{"role": "user", "content": "What is a tensor?"}],
    temperature=0,
    max_completion_tokens=32,
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

The service accepts one text choice, temperature, top-p, up to four stop strings,
a token budget and optional streaming usage. The default budget is 128 tokens.
A request must fit the decoder context including its rendered prompt and budget.
The request body limit is 1 MiB. The default queue holds four waiting requests.
A full queue returns HTTP 429. A stalled or disconnected stream cancels generation
when the bounded output channel stops accepting events.

SmolLM has no qualified tool template here and rejects tools. For
Qwen2.5-Coder-7B-Instruct, pass the pinned Q4_K_M GGUF file to `--model`.
For tools the adapter uses the pinned HF template. The embedded GGUF
version has doubled braces around the JSON example. The implementation
checks the full template hash before and after normalization.
See the [real SDK tool round trip](../../integrations/inference/check_tools.py)
for a prompt that explicitly requests the expected XML tags. Verify
`finish_reason == "tool_calls"` before using a call. The schema subset accepts
an object with named string, number, integer or boolean properties. It supports
one function call and one matching tool reply. The client executes the function.
Run the SDK test with an absolute interpreter path and loopback access.

```sh
cargo test --locked -p tnsr-serve
OPENAI_PYTHON=/path/to/python cargo test --locked -p tnsr-serve --lib openai_client -- --ignored
```
