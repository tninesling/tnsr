# Workday Rust study

This is a from-scratch 32M pilot on one RTX 4080. All programming exercises target Rust. Python runs the offline data pipeline, job queue and compiler harness. See [recipe and results](../../../docs/rust-agent-workday.md).

## Reproduce

Use a new empty local directory, the pinned Router checkout, a local CUDA toolchain and the verified [overnight banks](../night/README.md). The collector cross-checks validation families against `data/scaling-v1/corpus/provenance.jsonl`. The reference environment has Python 3.12, NumPy 2.3.5, PyArrow 20.0.0, tokenizers 0.21.4, rustup and bubblewrap. The public input download and uncached crates need network access. The rest runs offline.

```bash
set -eu
d=data/workday-reproduction
mkdir "$d"
export RAYON_NUM_THREADS=4
bash integrations/rust_agent/day/fetch.sh "$d"
python3 -m integrations.rust_agent.day.rust "$d" --repo "$HOME/code/router"
cp data/rust-night/{verified.json,extended.json,challenge.json,train.jsonl,extra.jsonl,dev.jsonl,wide.jsonl,test.jsonl,transfer.jsonl,challenge.jsonl} "$d/"
python3 -m integrations.rust_agent.day.trees "$d"
cargo build --offline --release --example rust_agent
cp target/release/examples/rust_agent "$d/eval_cpu"
cp "$d/eval_cpu" "$d/sample_cpu"
cp "$d/eval_cpu" "$d/language_cpu"
cargo build --offline --release --features cuda --example rust_agent
cp target/release/examples/rust_agent "$d/trainer"
python3 -m integrations.rust_agent.day.bank "$d"
python3 -m integrations.rust_agent.day.sft "$d"
stop=$(date -d '+8 hours' +%s)
python3 -m integrations.rust_agent.day.watch "$d" "$stop" &
observer=$!
python3 -m integrations.rust_agent.day.queue "$d" "$stop"
wait "$observer"
python3 -m integrations.rust_agent.day.watch "$d" "$stop" --diagnostics
for arm in random-diverse warm-diverse; do
  python3 -m integrations.rust_agent.day.score "$d" "$d/$arm/step-500" dev wide tree_dev
done
python3 -m integrations.rust_agent.day.language "$d" "$d/warm-diverse/step-500"
python3 -m integrations.rust_agent.day.audit "$d"
python3 -m integrations.rust_agent.day.examples "$d"
```

The diagnostic command can also run concurrently with the queue. It uses the CPU to score English verb agreement after each stage and compare sampled development attempts. The observed run started the random diverse control during bank creation, then used `queue --running-control` to wait for it. A transient user service imposed a second wall-clock cutoff. Set a fresh deadline for any reproduction. A time-limited run may end early. To continue the same stream use `day.run ROOT DATASET NAME STEPS STOP --resume PATH` with the same dataset and a comma-separated list of absolute checkpoint steps. For a fresh optimizer use `--init PATH`. The launcher logs the full training command. Resume metrics go to a separate file. Checkpoints include optimizer state, model configuration, weights, cursor and hashes.

The tokenizer uses the v1 byte IDs and control IDs. Only the first 6 MB of training English, 4 MB of school texts, 2 MB of papers and 6 MB of Rust enter tokenizer fitting. Raw byte tokenization at inference uses the saved merges without pre-splitting. Bank provenance maps spans to individual files and documents. `bank/*.bin` has 1,022 little-endian uint16 values per row, with length and document-end flag preceding up to 1,020 token IDs. Regenerate into an empty directory if changing filters or preprocessing.

## Evaluation

The score files are grouped by checkpoint. Development includes 84 ordinary tasks, 70 expanded tasks and 64 held-out operation combinations. The primary comparison fixes every endpoint at 17,100 updates. For interactive use, rank those four endpoints by total development passes, then tree development passes, then lexicographic arm name. Keep evaluation results independent of that choice.

Only the `reward` probe requests stochastic generation. It adds a JSON object such as `"sampling":{"temperature":0.8,"seed":4080}` to an individual v1 request. Omitting it preserves greedy decoding. Use the selected run locally with this command.

```bash
python3 -m integrations.rust_agent.night.ask --root data/rust-day "Compute x times 7 plus 4"
```

The decoder prints source text. The automatic checker accepts a restricted expression inside a trusted Rust function, runs rustc metadata-only in a disposable namespace and checks constant assertions. It never runs generated executables. A passing test suite is finite evidence. Keep checkpoints and source data local.
