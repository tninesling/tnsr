# Local Rust tool reuse benchmark

This is the scripted CPU pilot for the [tool library proposal](../../../docs/rust-agent-tool-library.md).
It measures compilation and lookup costs for a checked-in comparator. It
does not run a language model, train a policy or accept generated code.

## Replay on Linux

Use Python 3.11+, the repository Rust toolchain, a C linker on PATH,
Bubblewrap with unprivileged namespaces, and util-linux. The runner expects
a merged /usr, /usr/lib64 and a compiler prefix containing bin/cc and its
linker support files. No downloads are needed once these are installed.
Choose two available CPU cores and an unused output path.

```bash
set -eu
umask 077
b=integrations/rust_agent/tool_library
out="$HOME/Documents/tnsr/tool-library-2026-12-19/replay-02"
nice -n 12 taskset -c 6,7 python3 "$b/replay.py" "$out" --count 30 --seed 1219
python3 "$b/summarize.py" "$out" > "$out/summary.json"
```

Use `--count 3` for a quick check. Each count adds one recurring session
and one independent one-off session per arm. The runner creates a fresh
output directory, records the toolchain and source digests in `config.json`
and appends successful requests to `timings.jsonl`. A failed check aborts
the run. The analysis rejects incomplete runs, duplicate keys, changed
fixtures and inconsistent output hashes. Temporary binaries are removed at
session end. Run analysis against the same revision.

## Workload and controls

Each recurring session plots one timing series, joins two shuffled series
by benchmark name, repeats on fresh data, flags regressions strictly above
5%, then applies the same rule to 100 pairs in one invocation. One-offs
rotate through plot, join and threshold. Sessions and arms are shuffled
with a recorded seed. Each arm sees the same data, with no tool sharing
between sessions except the explicit fixed catalog.

| Arm | Prebuilt catalog | On a missing capability |
|---|---|---|
| A | Empty | Build, check and discard |
| B | Simple join | Build, check and discard |
| C | Empty | Build, check and retain within the session |
| D | Simple join | Build, check and retain within the session |
| E | Join with optional threshold | All requests covered |

Every arm has the same built-in plot path and trusted SVG renderer. The
driver selects the minimum compatible fixture version by exact ID. The
two versions use one Rust source with a compile-time feature switch.
A threshold request forces an upgrade from v1. Version 2 supports both
modes. A real agent might anticipate the later request or perform the
threshold calculation outside the tool.

## Measurement boundaries

- Use one low-priority driver and one fresh rustc process per build.
  Compilation uses the standard library, no incremental state and no
  optimization. The OS file cache can stay warm. Catalog preparation,
  fixture generation and cleanup after response are outside the timer.
- Time lookup, any compilation and admission tests, invocation, reference
  checks, SVG serialization and XML parsing together. A fresh namespace
  isolates each compiler and tool invocation. The host checks the actual
  joined rows, labels, chart counts and matching SVG hashes across arms.
  This checks consistency, not human judgments of chart appearance.
- These process limits and fixtures are for this known source only. Do not
  use the driver as a sandbox for arbitrary programs. There is no general
  registry, model inference, dependency resolution or repair loop.
- Compare the sum of wall times across matched sessions. Bootstrap 5,000
  whole-session pairs with replacement for each cumulative saving.
  One-off p95 uses nearest rank across the 30 single requests per arm.
  Repeat latency pools requests 3 and 5, which differ in batch size.
  Inspect the per-position medians to distinguish them.
- The per-request CPU field uses host resource accounting and may miss
  work in namespace descendants. Use wall time for comparisons. The bytes
  field counts newly built executable sizes, not peak disk usage or
  retained space.
