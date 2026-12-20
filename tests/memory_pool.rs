//! StatsAlloc measures process-wide allocations. Keep this test in its
//! own binary so other test threads cannot affect the allocation budget.
#[path = "memory/chain.rs"]
mod chain;
use chain::{NODE_BYTES, run_chain};

#[test]
fn chain_execution_reuses_pooled_buffers() {
    // After the first few nodes every allocation is served by the pool, so
    // OS-level allocation stays flat as depth grows.
    let (_, allocated_50) = run_chain(50);
    let (_, allocated_100) = run_chain(100);

    assert!(
        allocated_100 < 10 * NODE_BYTES,
        "expected pooled reuse, got {allocated_100} bytes allocated"
    );
    assert!(
        allocated_100 <= allocated_50 + NODE_BYTES,
        "allocation should not grow with depth: {allocated_50} vs {allocated_100}"
    );
}
