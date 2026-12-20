use super::*;
use crate::tile::test_support::attention::*;

#[test]
fn batched_attention_roles_full_grid_and_k16_rounding_contract() {
    assert_eq!(
        BatchedAttentionBf16TilePolicy::default(),
        BatchedAttentionBf16TilePolicy::Off
    );
    for (m, n, k, role) in [
        (512, 512, 64, AttentionTileRole::Scores),
        (512, 64, 512, AttentionTileRole::QueryWidth),
        (64, 512, 512, AttentionTileRole::WidthQuery),
    ] {
        for (batch, heads) in [(8, 8), (16, 8), (32, 8)] {
            let mut region = fixture(batch, heads, m, n, k);
            model_views(&mut region);
            for policy in [
                BatchedAttentionBf16TilePolicy::TallScores,
                BatchedAttentionBf16TilePolicy::WideScores,
            ] {
                let c = policy.candidate(&region, resources(), true).unwrap();
                assert_eq!(c.role, role);
                assert_eq!(c.schedule.logical_shape, region.schedule.logical_shape);
                assert_eq!(
                    c.schedule.instruction_tile,
                    MatMulTile {
                        m: 16,
                        n: 16,
                        k: 16
                    }
                );
                assert_eq!(c.schedule.storage_dtype, DType::BF16);
                assert_eq!(c.schedule.operand_dtype, DType::BF16);
                assert_eq!(c.schedule.warp_fragments, (2, 2));
                assert_eq!(c.schedule.warp_topology.0 * c.schedule.warp_topology.1, 8);
                let expected = if role == AttentionTileRole::WidthQuery
                    || (role == AttentionTileRole::Scores
                        && policy == BatchedAttentionBf16TilePolicy::WideScores)
                {
                    (64, 128)
                } else {
                    (128, 64)
                };
                assert_eq!((c.schedule.block_tile.m, c.schedule.block_tile.n), expected);
                let ctas = batch * heads * (m / expected.0) * (n / expected.1);
                assert!(ctas >= 128);
                // Tile geometry does not split K or reset an output accumulator:
                // every element still consumes these same increasing K16 chunks.
                let old_k16: Vec<_> = (0..k).step_by(region.schedule.instruction_tile.k).collect();
                let new_k16: Vec<_> = (0..k).step_by(c.schedule.instruction_tile.k).collect();
                assert_eq!(old_k16, new_k16);
            }
            assert!(
                BatchedAttentionBf16TilePolicy::Off
                    .candidate(&region, resources(), true)
                    .is_none()
            );
            assert!(
                BatchedAttentionBf16TilePolicy::TallScores
                    .candidate(&region, resources(), false)
                    .is_none()
            );
        }
    }
}
#[test]
fn batched_attention_rejects_small_batches_tails_rank_and_resource_changes() {
    let policy = BatchedAttentionBf16TilePolicy::TallScores;
    for (b, h, m, n, k) in [
        (1, 8, 512, 64, 512),
        (7, 8, 512, 64, 512),
        (0, 8, 512, 64, 512),
        (8, 8, 511, 64, 512),
        (8, 8, 512, 63, 512),
        (8, 8, 512, 512, 32),
        (8, 8, 512, 512, 128),
        (8, 8, 512, 128, 512),
        (8, 8, 64, 512, 256),
    ] {
        if b == 0 {
            continue;
        } // MatMulRegion itself rejects zero geometry.
        assert!(
            policy
                .candidate(&fixture(b, h, m, n, k), resources(), true)
                .is_none()
        );
    }
    let base = fixture(8, 8, 512, 512, 64);
    let mut zero = base.clone();
    zero.output_shape[0] = 0;
    zero.batch_shape[0] = 0;
    assert!(policy.candidate(&zero, resources(), true).is_none());
    let mut bias = base.clone();
    bias.epilogue_operations.push(crate::tile::RegionOp {
        node: bias.members[0],
        output: crate::tile::RegionValue(99),
        kind: crate::tile::RegionOpKind::Binary {
            op: crate::tensor::BinaryOp::Add,
            lhs: bias.matmul_value,
            rhs: bias.lhs_value,
        },
    });
    assert!(policy.candidate(&bias, resources(), true).is_none());
    for change in 0..8 {
        let mut r = base.clone();
        match change {
            0 => r.output_shape = vec![64, 512, 512],
            1 => r.batch_shape = vec![64],
            2 => r.schedule.storage_dtype = DType::F32,
            3 => r.schedule.operand_dtype = DType::F32,
            4 => r.schedule.plan = MatMulPlan::ScalarF32,
            5 => {
                r.schedule.block_tile = MatMulTile {
                    m: 64,
                    n: 64,
                    k: 32,
                }
            }
            6 => r.schedule.instruction_tile.k = 8,
            7 => r.outputs[0].value = crate::tile::RegionValue(999),
            _ => unreachable!(),
        }
        assert!(
            policy.candidate(&r, resources(), true).is_none(),
            "change {change}"
        );
    }
    for budget in [
        MatMulResources {
            shared_bytes_per_block: 31 * 1024,
            ..resources()
        },
        MatMulResources {
            shared_bytes_per_sm: 63 * 1024,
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
        assert!(policy.candidate(&base, budget, true).is_none());
    }
}
#[test]
fn batched_attention_proves_whole_maps_and_rejects_unsupported_batch_views() {
    let policy = BatchedAttentionBf16TilePolicy::WideScores;
    for (m, n, k) in [(512, 512, 64), (512, 64, 512), (64, 512, 512)] {
        let mut base = fixture(8, 8, m, n, k);
        model_views(&mut base);
        assert!(policy.candidate(&base, resources(), true).is_some());
        if (m, n, k) == (512, 64, 512) {
            let mut transposed = base.clone();
            transposed.inputs[0].tensor =
                transposed.inputs[0].tensor.permute(&[0, 1, 3, 2]).unwrap();
            assert!(policy.candidate(&transposed, resources(), true).is_some());
        }
        for change in 0..8 {
            let mut r = base.clone();
            let input = &mut r.inputs[0];
            match change {
                0 => input.tensor.dtype = DType::F32,
                1 => input.tensor.predicate = Some(crate::tile::IndexPredicate::And(vec![])),
                2 => input.tensor.out_of_bounds = Some(crate::tile::ScalarValue::F32(0)),
                3 => input.tensor = input.tensor.permute(&[1, 0, 2, 3]).unwrap(),
                4 => input.source_shape[0] *= 3,
                5 => input.tensor.access.results[0] = crate::tile::IndexExpr::Const(0),
                6 => {
                    input.tensor.access.results[0] = crate::tile::IndexExpr::Add(
                        Box::new(input.tensor.access.results[0].clone()),
                        Box::new(crate::tile::IndexExpr::Const(1)),
                    )
                }
                7 => {
                    input.tensor.access.results[0] = crate::tile::IndexExpr::Sub(
                        Box::new(input.tensor.access.results[0].clone()),
                        Box::new(crate::tile::IndexExpr::Const(1)),
                    )
                }
                _ => unreachable!(),
            }
            assert!(
                policy.candidate(&r, resources(), true).is_none(),
                "m{m}n{n}k{k} change{change}"
            );
        }
    }
}

#[test]
fn batched_attention_by_grid_keeps_role_grid_threshold_and_old_bh_guards() {
    use BatchedAttentionBf16TilePolicy::{TallScores, TallScoresByGrid, WideScores};
    for (batch, heads) in [
        (1, 1),
        (1, 3),
        (1, 4),
        (2, 8),
        (1, 31),
        (4, 8),
        (7, 9),
        (8, 8),
    ] {
        let batch_heads = batch * heads;
        for (m, n, k, minimum_heads) in [(512, 512, 64, 4), (512, 64, 512, 32), (64, 512, 512, 32)]
        {
            let mut region = fixture(batch, heads, m, n, k);
            model_views(&mut region);
            let new = TallScoresByGrid.candidate(&region, resources(), true);
            assert_eq!(
                new.is_some(),
                batch_heads >= minimum_heads,
                "BH{batch_heads} {m}x{n}x{k} batch={:?} tile={:?} operand_proof={:?}",
                region.batch_shape,
                region.schedule.block_tile,
                operands(&region)
            );
            for old in [TallScores, WideScores] {
                assert_eq!(
                    old.candidate(&region, resources(), true).is_some(),
                    batch_heads >= 64
                );
            }
            if let Some(new) = new {
                assert_eq!(new.schedule.block_tile.m, if m == 64 { 64 } else { 128 });
                assert_eq!(new.schedule.block_tile.n, if m == 64 { 128 } else { 64 });
                #[cfg(feature = "cuda")]
                assert!(
                    new.configure(
                        &region,
                        super::super::MatMulSharedLayout::Auto,
                        super::super::MatMulPipeline::Auto,
                        true,
                        resources()
                    )
                    .is_some()
                );
                #[cfg(feature = "cuda")]
                assert!(
                    new.configure(
                        &region,
                        super::super::MatMulSharedLayout::Auto,
                        super::super::MatMulPipeline::Synchronous,
                        true,
                        resources()
                    )
                    .is_none()
                );
            }
            assert!(
                TallScoresByGrid
                    .candidate(&region, resources(), false)
                    .is_none()
            );
        }
    }
    // Lower BH admission does not bypass full-volume, type, resource or shape guards.
    let base = fixture(1, 16, 512, 512, 64);
    let mut bad = base.clone();
    bad.inputs[0].tensor.dtype = DType::F32;
    assert!(
        TallScoresByGrid
            .candidate(&bad, resources(), true)
            .is_none()
    );
    bad = base.clone();
    bad.inputs[0].tensor.predicate = Some(crate::tile::IndexPredicate::And(vec![]));
    assert!(
        TallScoresByGrid
            .candidate(&bad, resources(), true)
            .is_none()
    );
    let mut too_small = resources();
    too_small.shared_bytes_per_block = 16 * 1024;
    assert!(TallScoresByGrid.candidate(&base, too_small, true).is_none());
    assert!(
        TallScoresByGrid
            .candidate(&fixture(1, 16, 511, 512, 64), resources(), true)
            .is_none()
    );
}
