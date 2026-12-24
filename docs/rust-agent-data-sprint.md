# Apollo Rust data sprint · December 18, 2026

For tonight, I recommend a Rust-heavy continuation from the 32M foundation at step 96,000, with the original tokenizer and English replay. Keep the supervised instruction run separate. Reserve the GPU for Forty-Five until handoff. No training launch is part of this plan.

## Why change the data?

The [workday study](rust-agent-workday.md) used a snapshot of Router and reached all 817 locked registry archives. The resulting training bank had 52,844 chunks from 12,437 retained Rust files. The 849 Router workspace files supplied 4,857,796 tokens, versus 44,243,898 from dependencies. The training schedule drew 184,800 Rust rows, about 3.5 passes by row count. The 141,367,051 Rust continuation and infill targets include repetition. Archive coverage, retained source and actual training exposure answer different questions.

The [new instruction set](../integrations/rust_agent/retention/README.md) has 5,632 synthetic training tasks. They give useful verified supervision but won't supply hours of diverse source training. Keep the original 21 handwritten challenges and 384 synthetic test tasks out of training.

## Shared contract before parallel work

Use separate worktrees based on the same Rust data commit. Keep datasets, code examples, patches and manifests local under ignored data directories, with one output directory per worker. No changes to the Forty-Five checkout. Reuse the current tokenizer, [row format](../integrations/rust_agent/README.md) and [Router time boundaries](../integrations/rust_agent/router-split.json).

Produce immutable candidate records with source family, revision or verified crate checksum, path and byte span, license metadata, content hash, duplicate group, task kind, split, input and target token counts, and verification status. Keep oracles and hidden tests separate from model inputs. Report accepted, rejected and quarantined counts and reasons. A raw source file, historical target and compiler-verified task have different evidence requirements.

The coordinator owns split assignment and the final manifest. Pin the new evaluation suite before any selection or mixing. The 81 compiler and 34 parser files in the old apollo-rs validation family cannot silently enter training. My recommendation is a versioned second split. Freeze genuinely unseen cases from other families and later edits, rescore the unmodified foundation, then admit eligible older apollo-rs material. Retire contaminated validation scores. If this is not ready tonight, quarantine that entire family and use the original split.

## Three parallel assignments

### A · Apollo source and history

1. Inventory pinned Router and apollo-federation, apollo-rs and apollo-mcp-server. Verify package ownership and aliases. Use committed objects only. Identify missing workspace members and rejected files worth reviewing.
2. Mine Router changes through the training revision only. The local history offers 3,293 first-parent commits touching Rust through the cutoff. Count qualified changes, not commits. Exclude merges with unclear provenance, generated churn, renames and formatting-only edits.
3. Extract changed functions and small coherent hunks with their parent context. Keep only novel implementations. Suppress repeated unchanged bodies across releases. Include relevant docs, trait signatures, nearby errors and test context within budget.
4. Produce separately tagged examples for function completion, expression infill and before-to-after edits. For actual repair requests, use evidence available before the fix. Reject commit text that gives away the answer. Preserve added regression tests as private checks.
5. Deliver a source manifest, a patch manifest, novel token counts per repository, and a stratified sample of 20 accepted and 10 rejected examples for review.

### B · Dependency coverage and corpus quality

1. Compare each workspace lock graph with the prior bank. MCP Server has 328 additional locked name/version pairs, only 81 names new to the comparison. Verify reachability and checksum before counting any as usable. The apollo-rs checkout has no tracked root lockfile. Use verified parent lockfiles or mark resolution gaps explicitly.
2. Prioritize actual Router dependencies used in parsing, schema validation, async services, routing, serialization and error handling. Separate direct, transitive, test and platform-only crates. Keep legitimate unit tests and docs. Remove generated tables, fixtures dominated by literals, bindings and vendored copies.
3. Scan candidates for likely credentials, private values, license gaps and prohibited sources before publication. Quarantine uncertain data. Record provenance for every retained span.
4. Cluster exact and near duplicates at file, function and edit level across repositories, releases, forks, registry archives and previous banks. Keep related examples in the same split. Check target overlap against held-out material without exporting test answers to workers.
5. Produce a sampling report showing new source versus repeated exposure, effective passes by family, top contributors and padding. Use [full coverage and weighted sampling](../integrations/rust_agent/apollo/README.md#weighted-rust-packs) after removing duplicate spans across versions. No target volume justifies relaxing the quality filters.

### C · Independent evaluation and verification

1. Freeze separate development and sealed test manifests. Keep the existing Router temporal test range sealed. The saved Router development file contains only seven edits. Expand development using eligible revisions and other repositories, and report actual counts if eligibility is sparse.
2. Build a held-out set of realistic tasks covering Option/Result, ownership, iterator chains, GraphQL parsing, validation, async plumbing and small fixes. Seek at least 100 real cases across suites. Record which require workspace context and which fit a 1,024-token prompt plus answer.
3. For executable cases, verify gold passes and a plausible wrong edit fails for the intended reason. For bug fixes, verify parent failure and fixed-version success where feasible. Use isolated, offline checks. Keep unsupported Cargo or runtime cases in a separate unverified bucket.
4. Score historical edits with exact match and target loss separately from actual compile and test passes. Run header-only, no-instruction and shuffled-instruction controls. Include the 32 rewording pairs only in the locked final assessment.
5. Run the same development suite on the unchanged foundation and Run C where context permits. Publish denominators, exclusions, token limits, per-domain results and a contamination audit. Reserve final tests for selected checkpoints.

## Coordinator · integration and overnight decision

- In parallel, agree on candidate schema and a miniature end-to-end fixture. Pin hashes and split rules. Check all workers' samples, verify packed target masks, inspect every shard with tnsr and round-trip a sample through decoding. Confirm fresh initialization from the foundation and a clean restore at an update boundary.
- Require no known held-out target leaks or unresolved source flags in released shards. Count verified repairs separately. Reject any supposed verified case whose reference fails or whose negative control passes. If an optional shard is late, omit it.
- Start with a proposed 60% Rust source continuation, 25% Rust infill and 15% existing language replay by rows. Monitor the actual supervised-token mix. Use a separate later supervised stage for verified edits and instructions. Keep the context at 1,024 for the first comparison.
- When Forty-Five releases the GPU, measure the actual mixture for 15–20 minutes. Compare a matched old-mix control with the new mix when capacity permits. Check loss by source, real edit accuracy, language retention, tokens per second and memory. Reserve checkpoints before and during continuation.
- Budget using measured throughput, time to handoff and the reviewed fresh-token inventory. Start with one pass over new material. Reassess before additional repeats. Stop on nonfinite loss, persistent validation degradation or a sustained language regression. Keep the best development checkpoint. If the data is thin, prefer a shorter controlled comparison to repeated overnight memorization.

## After the supervised baseline · reasoning and RL

1. Build a training-only repair environment with a bounded edit, public compiler feedback and one retry. Hide test inputs and diagnostics. Measure how often multiple samples from one prompt include both successes and failures.
2. Create verified examples of concise plans, patches, test choices and corrections. Compare direct edits against plan-then-edit at equal generation budgets. Use observable behavior for scoring. Leave private reasoning traces out of the data.
3. Audit reusable Forty-Five infrastructure for checkpointing, worker scheduling, masking and metrics. Check token-level action log probabilities, variable-length generation, EOS masks and reference-policy scoring independently.
4. Compare supervised training, successful-sample filtering and a small policy optimization pilot on the same starting weights. Reward hidden behavioral correctness, track compilation separately and penalize timeouts and invalid edits. Never reward verbosity. Evaluate first-attempt success, repair gain, tokens per successful fix and regressions on a fresh suite.
