# Rust tool reuse on the training workstation

**CPU pilot · December 19, 2026 · [Research proposal](rust-agent-tool-library.md) · [Replay instructions](../integrations/rust_agent/tool_library/README.md)**

Saving a compiled comparator cut total wait by **44.5%** across the
five-request sessions. With a basic comparator already installed, saving
its threshold-capable extension cut wait by **44.7%**. Both comparisons
cleared the proposed 20% savings threshold. A preinstalled tool that
covered every request was faster still.

The test used a scripted policy, a hand-written Rust fixture and exact
version lookup. It measures the opportunity from avoiding repeat builds.
Whether the 45M model can recognize a compatible tool or write one that
generalizes remains open.

## Measured wait

Each row includes 30 five-request sessions and 30 independent one-offs.
The build and reuse counts cover the recurring sessions only. Wait includes
sandbox startup, checks and local SVG generation. Each chart in the batch
represents one pair of runs.

| Strategy | Builds | Saved tool calls | Mean five-request wait | One-off p95 |
|---|---:|---:|---:|---:|
| A · Rebuild on every comparison | 120 | 0 | 1,131 ms | 352 ms |
| B · Prebuilt join, rebuild extensions | 60 | 0 | 637 ms | 313 ms |
| C · Save new tools | 60 | 60 | 628 ms | 349 ms |
| D · Prebuilt join, save extensions | 30 | 30 | 352 ms | 325 ms |
| E · All features prebuilt | 0 | 0 | 86 ms | 17 ms |

All **900 of 900** requests passed the reference checks without repair.
Every corresponding set of SVG hashes matched across arms. Each run
started with a fresh session directory. The benchmark paid for 330 on-demand
compilations including one-offs. Across these builds, median compile time
was 218 ms, p95 was 316 ms and median admission-test time was 23 ms.

| Comparison | Total recurring wait | Savings with 95% paired bootstrap interval | One-off p95 change |
|---|---:|---:|---:|
| C versus A | 33.93 s → 18.83 s | 44.5% [41.8%, 47.0%] | −1.1% |
| D versus B | 19.10 s → 10.56 s | 44.7% [42.3%, 47.2%] | +3.6% |

Neither observed one-off p95 increased by more than the proposed 10% limit.
With only 30 one-offs per arm, the second slowest request determines p95.
Treat that result as a screening check. The intervals resample 30 matched
sessions 5,000 times and describe variation within this workload only.

## When the savings appear

Mean cumulative wall time in milliseconds, rounded to one decimal.

| Request completed | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| 1. Plot | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 |
| 2. Join shuffled results | 267.3 | 14.7 | 280.2 | 14.1 | 14.5 |
| 3. Repeat on fresh data | 538.4 | 28.1 | 293.7 | 27.3 | 27.6 |
| 4. Add a threshold | 819.4 | 316.9 | 579.0 | 307.0 | 40.8 |
| 5. Compare 100 pairs | 1,130.9 | 636.7 | 627.6 | 352.0 | 86.1 |

The first clear advantage for C appears on request 3, the first reuse.
That request took a median **12.7 ms** in C and **271.0 ms** in A.
For D, the first reuse comes on request 5. The batch took **44.0 ms**
in D and **333.3 ms** in B. Each batch used one process for all 100 pairs.

## Interpretation and next experiment

Prefer an existing compatible tool. When a capability is missing and a
Rust build is necessary, retain the checked executable. For this workload,
one successful reuse justified keeping it. This experiment cannot say
when to compile instead of using a cheaper built-in operation. The scripted
policy deliberately requires a new version to highlight regressions.

Next, give the same request to the model with a compatible tool, a
near-match that lacks threshold support, or an empty library. Measure
selection errors and generation time separately. Include an option to
compose existing operations without compiling. Keep the fully prebuilt
arm as a reference for the cost of discovering a missing capability.

## Run record

Rust 1.90.0, Linux x86-64, two low-priority CPU cores (6 and 7), seed
1219, while GPU pretraining continued. The driver used fresh offline
Bubblewrap processes and a warmable operating-system file cache. Compiler
invocations used the standard library with zero optimization and one
codegen unit. The preinstalled catalog was built outside request timing.
No model inference, dependency downloads, generalized registry search or
background compilation was timed.

The local directory `~/Documents/tnsr/tool-library-2026-12-19/paired-30/`
contains `config.json`, `timings.jsonl` and `summary.json`. The config
records the fixture and runner digests. The unit test covers a value
exactly at 5%, a value above it, missing entries, a zero baseline and
duplicate input rejection.
