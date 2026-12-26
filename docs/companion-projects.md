# Applications and research tools

The tnsr workspace contains the framework, reusable training and inference
libraries, native examples and benchmarks. A standalone checkout supports
`cargo check --locked` and `cargo test --locked --workspace`.

The applications and reference tools are maintained in separate local
repositories. Commands that use them assume sibling checkouts. They are
optional for building and testing the framework.

| Sibling | Contents | Command from that checkout |
| --- | --- | --- |
| `../rust-agent` | Rust LM and infill trainers, evaluation, data preparation and RL experiments | `cargo test --locked --examples` |
| `../forty-five-integration` | Rust policy and PPO worker, restart fixtures and validation | `cargo test --locked --example forty_five_worker` |
| `../tnsr-research` | Reference implementations, integration tests, profiling, benchmark drivers and application checkpoint migration | `cargo build --locked --example tnsr-checkpoint` |

The converter uses the other two application checkouts for schema validation.
The Forty-Five game is independent of its integration worker. The reference
scripts for that worker are in `tnsr-research/integrations/forty_five`.
The optional OpenAI SDK smoke test uses an external client as described in
[the server guide](../crates/tnsr-serve/README.md).

## Reproducing earlier work

Each companion repository includes a `history/commits.tsv` map from the
original tnsr commit IDs to path-filtered commit IDs. Filtering changes tree
and commit hashes. Source blobs, authorship, dates and messages are preserved.
The original tnsr history remains intact.

Links to extracted source files in older reports use the
[last combined revision](https://github.com/tninesling/tnsr/tree/b3249e36d8a38f537a93fc091c937c2c8c7f406a).
To reproduce the historical directory layout without the local repositories,
use a separate checkout of that revision.

```sh
git worktree add --detach ../tnsr-combined b3249e36d8a38f537a93fc091c937c2c8c7f406a
```

Historical command records, checksums and file names describe the inputs
at the time of measurement. The original nine JSON records containing
embedded measurement scripts are preserved in `tnsr-research` at their
original paths. The framework copies retain the numerical results and
replace those scripts with archive locations and SHA-256 digests.
