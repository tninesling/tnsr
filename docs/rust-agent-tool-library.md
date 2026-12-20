# Teaching the Rust agent to build and reuse a local tool library

**Research proposal · 2026-12-19 · 45M Rust decoder · Single GPU**

Can a small coding agent get faster across a sequence of requests by saving
Rust programs it wrote earlier? The user should see a correct first result
quickly and pay less for subsequent changes. A growing directory of binaries
is useful only if the agent can find the right one, recognize its limits
and safely replace it when requirements change.

The initial experiment holds model weights fixed during each sequence.
A second experiment trains the agent to make better decisions about reuse.
This separates what the library contributes from what the model learns.

The [CPU pilot results](rust-agent-tool-results.md) show a 44.5% reduction
in recurring wait with scripted reuse. The model experiment remains open.

## A user session worth optimizing

Use the [SVG research proposal](rust-agent-diagrams.md) as the first
workload. The agent sees one request at a time. It has no advance notice
of which features will matter later.

| Request | One good response | What to check |
|---|---|---|
| Plot these benchmark timings. | Send a short chart specification to a built-in renderer. | First result latency and correct units |
| Compare two runs by benchmark name. | Write a Rust function that joins the inputs and emits chart records. | Match by name even when the rows are shuffled |
| Do the same for another crate. | Find and invoke the saved comparator on new data. | No source generation or rebuild |
| Highlight regressions above 5%. | Pass a threshold if supported, otherwise extend the comparator. | Test the boundary and preserve old behavior |
| Repeat for 100 pairs of runs. | Reuse the comparator and renderer in a batch. | Handle missing benchmarks and zero baselines explicitly |

Include sessions that end after the first request, switch topics or contain
a tempting but incompatible tool. An agent that compiles a general-purpose
charting library for every one-off plot should lose on user wait time.

## When does compilation pay off?

Compare two paths that both pass the same checks. Let `B` be the one-time
cost of creating a tool, including generation, compilation, tests and failed
attempts. Let `R` be the recurring cost of finding, invoking and checking it.
Let `D` be the cost of handling each request directly. After `n` uses the
tool saves time when **`B + n × R < n × D`**. If `R >= D`, more uses alone
cannot make it faster.

For illustration, suppose setup takes 7 seconds, a direct answer takes
2 seconds and reuse takes 0.25 seconds. These are hypothetical values.

| Uses | Direct, cumulative | Build once and reuse, cumulative |
|---:|---:|---:|
| 1 | 2 s | 7.25 s |
| 4 | 8 s | 8 s |
| 5 | 10 s | 8.25 s |
| 20 | 40 s | 12 s |

A faster fifth request cannot undo a frustrating first one. If a built-in
can satisfy the current request, return its result first. Test background
compilation as a separate policy with CPU and disk limits. Count abandoned
builds and contention even when they add no visible delay. For changing
requirements, charge every rebuild and measure actual cumulative latency.

## What persists between requests

Use a project-scoped directory under the local data root. For the pilot,
allocate a fresh directory per experimental session. Keep generated programs,
profiles and binaries outside the repository.

| Location | Contents |
|---|---|
| `tools/<id>/<version>/` | Rust source, manifest, locked dependencies, tests and examples |
| `artifacts/<build-key>/` | Immutable executable and build record |
| `registry.db` | Searchable descriptions, schemas, compatible versions, permissions and measured costs |
| `runs/<request-id>/` | Selected version, input digest, outcome, timings and verifier results |

The host exposes a small action vocabulary. The model can search, inspect a
contract, call a version, compose calls, propose source or revise an existing
version. A direct answer remains available. Retrieve a few short descriptions
by capability and input/output type. Load source only when needed for edits.
Treat descriptions as untrusted data. The host validates arguments and
resolves opaque IDs to immutable artifacts.

Start with a fixed Rust harness, a small typed SDK and prebuilt dependencies.
Generate a function body before attempting whole crates. Key builds by source,
lockfile, SDK, compiler, target and flags. Measure clean builds, incremental
rebuilds and executable cache hits separately. Changing only the data should
never require recompilation.

### Admission and rollback

1. Build candidates offline in an isolated workspace with a pinned toolchain
   and fixed dependencies. Exclude model-supplied build scripts, dependency
   changes and procedural macros in the first pilot.
2. Run candidates in isolation with bounded time, memory, processes and
   output. Provide only declared inputs and a private output directory.
   Deny network, credentials, registry writes and access to the host project.
   If isolation is unavailable, stop at a simulated tool call.
3. Check schemas, public examples, independent cases and regression tests.
   Validate output before displaying it. Only the host can publish a version.
   A passing test suite never grants additional permissions.
4. Publish atomically, preserve the prior version and pin callers to a
   compatible contract. Quarantine failures and support rollback. Cap
   storage and track unused versions. Keep the same isolation on every call.

## Train for decisions across requests

### 1. Generate sessions and verify the answers

Start with benchmark comparisons, folded-stack summaries and dependency
graph queries. Generate records from typed inputs and independent reference
functions. Vary names, ordering, units, missing values, graph shapes and
workload sizes. Include requests where selecting an existing tool would
silently give the wrong answer.

Split by task family, source project and generator template before producing
variants. Keep related requests and every derived tool in one split. Start
each evaluation session with a clean registry and artifact cache. Reuse
within that session is the behavior under test. Keep hidden cases, future
requests and reference implementations outside model-visible state.

### 2. Teach reuse with supervised examples

Start with short traces that select among several available tools. Then
teach argument construction, chaining, handling a failed call, writing a
missing function and revising it without breaking earlier callers. Pair the
same request with different library contents so the correct action changes.
For example, remove the comparator from one copy and supply an incompatible
milliseconds-only version in another.

Train only on model actions and generated Rust. Mask user text, compiler
messages and tool outputs. Check every demonstration by replaying it.
Mix in ordinary Rust exercises and monitor the [retention panel](rust-agent-retention.md).
Compare the parent and fine-tuned checkpoint on identical starting libraries.

### 3. Reward downstream value

The [current GRPO coordinator](../integrations/rust_agent/rl/LOOP.md)
scores individual answers with binary rewards. A session experiment needs
isolated library snapshots, multi-turn action masks and delayed feedback.
Start with two requests and branch from the same initial state. Sample
several first actions, then evaluate each branch on the same unseen follow-up
with a fixed continuation policy. Charge setup costs to the branch that
incurred them. Extend the horizon only after these comparisons are reliable.

Rank branches by correct requests completed under fixed per-request and
session deadlines. Break ties on hidden-case passes, then cumulative wait,
generated tokens and resource use. Give failed requests no speed bonus.
Disqualify permission violations. Assign no reward for writing, saving or
invoking a tool by itself. Use repeated timings or calibrated costs during
training and independent wall-clock measurements for evaluation.

## Does persistence help?

Run the same request streams with the same checkpoint, SDK, basic renderer,
context budget and deadlines. Reset conversation history between requests
for the primary comparison. Provide explicit inputs for each request.
Only the library can carry code forward.

| Arm | Available capabilities | Question |
|---|---|---|
| A · Ephemeral | Generate and run Rust, then discard it after each request | What does repeated generation cost? |
| B · Fixed | A plus a frozen catalog of human-written tools | How far does ordinary tool selection get us? |
| C · Persistent | A plus the agent's own saved programs, initially empty | Can it recover its investment without a head start? |
| D · Combined | B plus the ability to add and revise its own tools | Does learning new tools add value to a good catalog? |

Compare C with A and D with B. Run the same comparisons before and after
reuse training. Add a diagnostic that supplies the best compatible tool ID
to distinguish poor retrieval from poor implementation. Replay selected
sessions with the saved executable removed to measure the benefit of caching
separately from retaining the source.

Report correctness on first attempts and after repair, hidden-case pass
rate, first-request latency, median and p95 repeat latency, total wait per
session, builds, tokens, CPU time and disk use. Count a reuse hit only when
a previously saved version passes on fresh inputs. Report one-off sessions
separately. Estimate uncertainty by resampling whole sessions.

## First pilot and decision rule

Start on CPU with a scripted policy and a hand-checked comparator. Replay
30 distinct sessions of five requests and 30 one-off requests per arm.
Measure where the cumulative latency curves cross on this machine. This
establishes whether there is a worthwhile opportunity before spending GPU
time on policy training.

For the model pilot, provisionally require **at least 20% less total wait**
on recurring sessions than the matched nonpersistent arm, no reduction in
correct requests, and at most 10% higher p95 latency on one-off requests.
Freeze thresholds before evaluating the model. Treat the small pilot as a
screening test and confirm promising results on a larger held-out panel.

If even a scripted policy cannot break even, improve build or invocation
costs first. If it can, but the agent misses existing tools, prioritize
retrieval and selection training. If tools fail on new inputs, prioritize
generalization tests and Rust repair. The first deliverable is a replayable
session benchmark and a latency report.
