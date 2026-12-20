# Teaching the Rust agent to draw and read software diagrams

**Research proposal · 2026-12-19 · One 16 GB GPU**

Start with a text-only experiment on a copy of the 45M Rust decoder. Teach
the agent to choose what belongs in a diagram, express it compactly and
check the result. Let a renderer handle layout and arithmetic. Add
image inputs when the agent needs to read a diagram whose source is missing.

The first useful demonstration is an edit. Ask the agent to show the imports
around a Rust module, remove one dependency, and explain which modules are
still reachable. An engineer should be able to follow every original arrow
back to source and see exactly what changed in the hypothetical view.

The [persistent tool library study](rust-agent-tool-library.md) uses a
sequence of chart requests to measure when compiling and saving a custom
Rust program pays off.

## What the model learns

| User request | Model output | Tool responsibility |
|---|---|---|
| Show the dependencies relevant to this change | A set of directed edges with evidence IDs | Extract candidate imports, validate evidence and render SVG |
| Remove an edge and explain the impact | An edit and a path, or an explicit no-path answer | Apply the edit and check reachability |
| Show where parsing spends CPU samples | A profile ID, a stack prefix, a metric and a highlight | Aggregate the samples and draw a flame graph |
| Make a custom visualization for a new profile format | A small Rust function over typed records | Run isolated tests against new inputs and render its output |
| Read an architecture screenshot | Recovered labels and edges | Score against the source graph when available |

**Three capabilities need separate scores.** Calling a renderer demonstrates
tool use. Writing a renderer demonstrates programming. Reading a screenshot
demonstrates perception. The first two can use ordinary text tokens.

## What the Apollo pilot established

A local feasibility study scanned 655 source files at Router revision
`6fb9d0cc21e79d3cab8d4fa7f00b6d853917b54d`. Of those, 383 had eligible
imports. Combining two files at a time produced 2,469 distinct labeled
Router views and 1,161 Federation views. We sampled 32 per crate, with
4–8 modules per view, two layouts per graph and six questions per graph.

An arrow means the source file contains an eligible top-level
`use crate::module::…` declaration targeting another module. The extractor
skips declarations marked with `cfg` or `cfg_attr`. It does not resolve
macros, infer calls or establish that any runtime request follows the path.
A missing edge means **absent from this view**.

| Representation | Samples | Median tokens | Maximum tokens |
|---|---:|---:|---:|
| Sorted edge list | 64 | 27.5 | 65 |
| Unstyled DOT | 64 | 57 | 111 |
| Mermaid | 64 | 85 | 130 |
| Full Graphviz SVG, including styling | 128 | 4,126.5 | 6,222 |

These are file lengths under the local Rust tokenizer, before prompts.
Even the shortest rendered SVG took 2,566 tokens. All edge lists fit in
65. That makes a compact target practical at 512 or 1,024 positions.
Handwritten minimal SVG could be much shorter than Graphviz output and
deserves its own small control.

The study measured representation cost. **No model accuracy was measured.**
The 384 questions share just 64 graphs. Federation was set aside for the
pilot, but both crates come from the same repository and may have appeared
in pretraining. Neither is evidence of transfer to unseen repositories.

Local audit files live under
`~/Documents/tnsr/architecture-2026-12-19/study/`. The report records the tokenizer and graph
digests and text counts. For the SVG row, tokenize each of the 128 raw
`*.svg` files with `~/Documents/tnsr/runs/rust-day/tokenizer.json`.

## Build the training data from facts

Keep one canonical record per graph or profile. Derive prompts, accepted
answers, edits, renders and checks from that record. A larger model can
paraphrase requests. A graph algorithm or a profile aggregation supplies
the answer key.

### Architecture example

Suppose three verified imports yield the following toy view.

```text
api -> cache
api -> parser
parser -> cache
```

Ask “If we remove the direct import from api to cache, can api still
reach cache?” The target is `yes | api -> parser -> cache`. Pair it with
a graph missing the last edge. The same question now requires `no`.
Score both answers together. Check any valid witness path, even if it
differs from the example solution.

Generate chains, diamonds, cycles, disconnected components and alternate
routes. Rotate names, order and question phrasing. Include insufficient
evidence and cases where the requested change would create a cycle.
For source tasks, give the model numbered excerpts and require each edge
to cite an excerpt. Compare it with a deterministic import extractor.
Where the extractor already solves the task, measure the agent on selecting
the requested view and explaining a change.

### Flame graph example

Use [folded stacks](https://docs.rs/inferno/latest/inferno/flamegraph/fn.from_reader.html)
as an interchange format. Here the last field counts CPU samples.

```text
main;parse;lex 60
main;parse 20
main;execute 20
```

A useful target for “highlight the biggest contributor below main” is
`focus=main/parse inclusive=80 self=20 total=100`. The renderer gives
`parse` 80% of the root width and `lex` 60% of the root width. The remaining
20 samples under `parse` end in that frame. Horizontal position carries
no time ordering. Verify the full stack prefix so identically named
functions under different callers stay distinct.

Start with synthetic counts, recursion, ties and repeated frame names.
Then use approved local profiles from Rust workloads. Preserve units and
collection method. Keep elapsed trace spans separate from sampled CPU
profiles. Never invent a measured speedup from a wide frame. A proposed
optimization needs a benchmark.

### Splits and provenance

Follow the [Rust agent data contract](../integrations/rust_agent/README.md#splits-and-provenance).
Record revision, path, byte ranges and license for source, and workload,
run ID, units and collector for profiles. Keep private artifacts local.

Split **before** making variants. Keep a graph, its edits, paraphrases,
styles and screenshots together. Reserve entire topology families and
workloads. Check for duplicate structures after renaming nodes. Audit
repository overlap with the parent checkpoint separately. Freeze a final
test set before choosing checkpoints. Report synthetic, familiar-source
and unseen-source scores separately.

## First experiment on one GPU

Treat the following numbers as starting budgets. Leave the main pretraining
run unchanged and run GPU comparisons sequentially.

1. **Establish baselines on CPU.** Generate 10,000 synthetic training
   cases, 1,000 development cases and 1,000 sealed test cases. Use half
   architecture and half profile tasks in each split. Check every target
   with an independent verifier. Include deliberately reversed arrows,
   wrong sample totals and plausible but unsupported labels as negative
   tests. Score the untouched parent, simple heuristics and exact tools.
2. **Supervise short answers.** Start from the same Rust checkpoint and
   tokenizer for each arm. Mask the prompt and train on the answer plus
   stop token. Start at 512 positions, log overflow and regenerate or
   bucket long cases at 1,024. Never truncate evidence or answers. Try
   one pass at a peak learning rate of `1e-5` with 30% of supervised
   tokens from [replay](rust-agent-retention.md). Evaluate at quarter
   intervals. Keep a Rust-only continuation at the same update budget.
3. **Compare output formats.** On a common subset that fits both ways,
   compare compact instructions with constrained, minimal SVG. Use the
   same prompts, examples and parent. Report coverage of the full set,
   accepted outputs per GPU-hour, target tokens, peak VRAM and latency.
   Score the rendered meaning in both arms. Longer outputs cost more even
   when the examples match.
4. **Test Rust generation separately.** Give a fixed function signature
   and a typed drawing API. Start with converting stacks into rectangles.
   Hold out input trees and dimensions. Check containment, proportional
   widths, escaped labels and stable ordering. Run generated Rust only
   in a resource-limited sandbox without network or host file access.
5. **Try reinforcement learning after supervised success.** Adapt the
   [bounded GRPO loop](../integrations/rust_agent/rl/LOOP.md) to a diagram
   verifier. Sample eight answers per training prompt. Start with binary
   rewards for correct, valid results. Keep the supervised reference
   fixed and skip tied groups. Log how many groups actually produce an
   update. If nearly all fail, simplify the task or add demonstrations.
   Compare with more supervised training at matched GPU time.

For the SVG arm, accept a small grammar of groups, rectangles, lines and
text with bounded numeric attributes. Reject scripts, event handlers,
external resources and unknown elements before rendering. Keep hover,
search and zoom in trusted viewer code. Score correctness before visual
polish. A well-spaced drawing with a reversed dependency fails.

## How we decide what to keep

These are proposed development thresholds for the first trial. Record
the parent scores and freeze thresholds before training.

| Question | Measurement and decision |
|---|---|
| Can we trust a generated view? | Require at least 95% valid outputs and 90% exact directed edge sets on synthetic dev. Report edge F1 and unsupported edges separately. |
| Does it follow changes? | Require both answers correct on at least 80% of counterfactual pairs. Report by topology and compare with the unchanged parent. |
| Can it read a profile? | Require at least 90% exact stack prefix, inclusive count and self count together. Break down errors by depth and repeated names. |
| Did we damage coding ability? | Reject a candidate that loses more than two of the 48 Rust development pairs or raises Rust validation loss by more than 5% relative to the parent. |
| Can it generalize? | Report the gap on reserved families and real workloads. Repeat promising runs with another seed before opening the sealed test set. |

Use first-attempt greedy decoding as the primary metric. Report one
verifier-assisted retry separately. Count malformed, timed-out and
unsupported outputs as failures. Group uncertainty estimates by original
graph or workload so multiple renderings do not inflate confidence.

## When to add image inputs

Only start this branch once the text model can answer the same questions
from correct graph data. Use the same underlying cases in three conditions.

1. Supply the canonical edges or folded stacks to measure reasoning.
2. Supply labels alone to measure how far names and dataset biases get us.
3. Supply only a screenshot and the question. Strip filenames, SVG text,
   metadata and answer-bearing captions.

For a first vision trial, use a small frozen vision encoder and train a
projection into the decoder's 512-dimensional embedding space. Freeze the
decoder initially. With 16-pixel patches, a 512 × 512 image yields 1,024
patches. Pooling 2 × 2 or 4 × 4 neighborhoods gives 256 or 64 visual
positions. Compare both budgets at 1,024 total positions. Measure actual
VRAM and throughput before unfreezing any additional layers.

Train label and edge recovery first, then question answering. Vary fonts,
orientations and layouts independently from the answer. Hold out a renderer
and evaluate real screenshots separately. Measure label accuracy, directed
edge F1, paired answers and the gap to the canonical input. If providing
gold labels fixes most failures, investigate text resolution or OCR.
If even gold edges fail, work on graph reasoning first.

[SmolVLM](https://arxiv.org/abs/2504.05299) motivates the visual token
budget comparison. [DiagramGenBenchmark](https://arxiv.org/abs/2411.11916)
and [SADU](https://arxiv.org/abs/2604.04009) offer examples of generation,
editing and diagram comprehension evaluations. Their results do not
predict performance at 45M parameters.

**The first deliverable** is a CPU-only generator, split manifest, independent
verifier and baseline report for the two worked examples and their
variants. That gives us a way to decide whether the next GPU hour should
go to data quality, graph reasoning, SVG generation or visual perception.
