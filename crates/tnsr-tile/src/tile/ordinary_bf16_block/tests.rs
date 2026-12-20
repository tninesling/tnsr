use super::*;
use crate::tile::test_support::ordinary::*;

#[test]
fn ordinary_four_warp_changes_only_declared_threads_and_preserves_k16_shared_layouts() {
    for orientation in [(false, false), (false, true), (true, false), (true, true)] {
        let r = region(orientation);
        let old = r.schedule;
        let new = region_candidate(&r, resources()).unwrap();
        let mut expected = old;
        expected.block_threads = (32, 4, 1);
        assert_eq!(new, expected);
        assert_eq!(new.shared_mem_bytes(), old.shared_mem_bytes());
        assert_eq!(new.warp_fragments, (2, 2));
        assert_eq!(new.warp_topology, (2, 2));
        assert_eq!(new.thread_count(), 128);
        assert_eq!(
            (0..old.logical_shape.k)
                .step_by(old.instruction_tile.k)
                .collect::<Vec<_>>(),
            (0..new.logical_shape.k)
                .step_by(new.instruction_tile.k)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn ordinary_four_warp_rejects_other_families_tails_pipeline_and_resource_changes() {
    let old = schedule(2048, 256, 64, (false, false));
    for change in 0..15 {
        let mut bad = old;
        match change {
            0 => bad.storage_dtype = DType::F32,
            1 => bad.operand_dtype = DType::F16,
            2 => bad.plan = MatMulPlan::ScalarF32,
            3 => bad.pipeline_stages = 1,
            4 => bad.async_operands = (true, false),
            5 => bad.copy_bytes = 4,
            6 => bad.reuse_shared_memory = false,
            7 => bad.warp_topology = (2, 4),
            8 => bad.warp_fragments = (2, 1),
            9 => bad.block_threads = (16, 16, 1),
            10 => bad.block_tile.m = 128,
            11 => bad.logical_shape.m = 2049,
            12 => bad.logical_shape.n = 255,
            13 => bad.logical_shape.k = 65,
            14 => bad.instruction_tile.k = 8,
            _ => unreachable!(),
        }
        assert!(
            candidate(
                bad,
                &[bad.logical_shape.m, bad.logical_shape.n],
                resources()
            )
            .is_none(),
            "change{change}"
        );
    }
    assert!(candidate(old, &[1, 2048, 256], resources()).is_none());
    assert!(
        candidate(
            schedule(512, 512, 64, (false, false)),
            &[512, 512],
            resources()
        )
        .is_none()
    );
    let mut small = resources();
    small.shared_bytes_per_sm = 30 * 1024;
    assert!(candidate(old, &[2048, 256], small).is_none());
    small = resources();
    small.registers_per_sm = 32 * 1024;
    assert!(candidate(old, &[2048, 256], small).is_none());
    assert!(
        candidate(
            old.with_experimental_bf16_eight_compute_warps(),
            &[2048, 256],
            resources()
        )
        .is_none()
    );
}

#[test]
fn ordinary_four_warp_requires_whole_aligned_nonoverlapping_bounded_maps() {
    let base = region((false, false));
    for change in 0..6 {
        let mut bad = base.clone();
        let a = &mut bad.inputs[0];
        match change {
            0 => a.tensor.predicate = Some(crate::tile::IndexPredicate::And(vec![])),
            1 => a.tensor.out_of_bounds = Some(crate::tile::ScalarValue::F32(0)),
            2 => a.tensor.access.results[0] = crate::tile::IndexExpr::Const(0),
            3 => a.source_shape[0] /= 2,
            4 => {
                a.tensor.access.results[0] = crate::tile::IndexExpr::Sub(
                    Box::new(a.tensor.access.results[0].clone()),
                    Box::new(crate::tile::IndexExpr::Const(1)),
                )
            }
            5 => a.tensor.dtype = DType::F32,
            _ => unreachable!(),
        }
        assert!(region_candidate(&bad, resources()).is_none(), "map{change}");
    }
}
