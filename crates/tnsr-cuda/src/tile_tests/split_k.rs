use crate::graph::TensorGraph;
use crate::tile::test_support::split_k::*;
use crate::tile::{DType, MatMulRegion, MatMulResources, MatMulTile, SplitKBf16TilePolicy};

#[test]
fn square64_final_resource_proof_f32_partial_output_and_full_fallback() {
    use crate::tile::{Stmt, TileGraph};
    let r = fixture(512, 1408, 4096);
    let old = r.clone();
    let c = SplitKBf16TilePolicy::Square64
        .candidate(&r, 4, 16384, resources(), true)
        .unwrap();
    let (schedule, ir) = c.partial_ir(&r, resources(), true).unwrap();
    assert_eq!(
        schedule.block_tile,
        MatMulTile {
            m: 64,
            n: 64,
            k: 32
        }
    );
    assert_eq!(schedule.shared_mem_bytes(), 18432);
    assert_eq!(schedule.pipeline_stages, 2);
    assert_eq!(schedule.copy_bytes, 16);
    assert_eq!(schedule.async_operands, (true, true));
    assert_eq!(ir.shared_mem_bytes, 18432);
    assert_eq!(
        ir.params.iter().map(|p| p.dtype).collect::<Vec<_>>(),
        [DType::BF16, DType::BF16, DType::F32]
    );
    let body = &ir.body.stmts;
    let exchange = body
        .iter()
        .position(|s| matches!(s, Stmt::ConvertLayout { .. }))
        .unwrap();
    assert!(matches!(body[exchange - 3], Stmt::AsyncWait));
    assert!(matches!(body[exchange - 2], Stmt::Barrier));
    assert!(c.configure(&r, resources(), false).is_none());
    for budget in [
        MatMulResources {
            shared_bytes_per_block: 18431,
            ..resources()
        },
        MatMulResources {
            shared_bytes_per_sm: 36863,
            ..resources()
        },
        MatMulResources {
            registers_per_sm: 65535,
            ..resources()
        },
        MatMulResources {
            threads_per_sm: 511,
            ..resources()
        },
    ] {
        assert!(c.configure(&r, budget, true).is_none());
    }
    assert_eq!(
        r, old,
        "rejected proof cannot install a synchronous half-candidate"
    );
    let mut changed = r.clone();
    changed.inputs[0].tensor.source = crate::graph::NodeIndex::new(999);
    assert!(
        c.configure(&changed, resources(), true).is_none(),
        "stale source descriptor"
    );
    let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
    tiles.region_kernels = vec![crate::tile::graph::TileRegionKernel { region_id: 0, ir }];
    tiles.optimize_indices().unwrap();
    let source = crate::ptx::PtxGraph::from(tiles).module_source();
    assert!(source.contains("st.global.f32"));
    assert!(!source.contains("st.global.b16"));
}

mod gpu_tests;
