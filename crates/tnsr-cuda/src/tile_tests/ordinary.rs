use crate::graph::TensorGraph;
use crate::tile::ordinary_bf16_block::region_candidate;
use crate::tile::test_support::ordinary::*;

#[test]
fn ordinary_four_warp_generated_ir_covers_copies_stores_and_final_drain() {
    use crate::tile::{Dim, Expr, Stmt, TileGraph};
    fn eval(e: &Expr, x: i64, y: i64) -> i64 {
        match e {
            Expr::Const(v) => *v,
            Expr::ThreadIdx(Dim::X) => x,
            Expr::ThreadIdx(Dim::Y) => y,
            Expr::ThreadIdx(Dim::Z) | Expr::BlockIdx(_) => 0,
            Expr::BlockDim(Dim::X) => 32,
            Expr::BlockDim(Dim::Y) => 4,
            Expr::BlockDim(Dim::Z) => 1,
            Expr::Var(v) if v == "k_tile" => 0,
            Expr::Add(a, b) => eval(a, x, y) + eval(b, x, y),
            Expr::Sub(a, b) => eval(a, x, y) - eval(b, x, y),
            Expr::Mul(a, b) => eval(a, x, y) * eval(b, x, y),
            Expr::FloorDiv(a, b) => eval(a, x, y) / i64::try_from(*b).unwrap(),
            Expr::Mod(a, b) => eval(a, x, y) % i64::try_from(*b).unwrap(),
            Expr::ShiftRight(a, b) => eval(a, x, y) >> *b,
            Expr::BitAnd(a, b) => eval(a, x, y) & i64::try_from(*b).unwrap(),
            _ => panic!("unexpected generated matmul expression {e:?}"),
        }
    }
    for orientation in [(false, false), (false, true), (true, false), (true, true)] {
        let mut r = region(orientation);
        r.schedule = region_candidate(&r, resources()).unwrap();
        let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
        tiles.add_matmul_regions(std::slice::from_ref(&r)).unwrap();
        let ir = &tiles.matmul_region_kernels[0].ir;
        ir.validate_layouts().unwrap();
        assert_eq!(ir.shared_mem_bytes, r.schedule.shared_mem_bytes());
        let body = &ir.body.stmts;
        let kloop = body
            .iter()
            .position(|s| matches!(s, Stmt::ForLoop { .. }))
            .unwrap();
        let Stmt::ForLoop { body: mainloop, .. } = &body[kloop] else {
            unreachable!()
        };
        for stage in [&body[..kloop], mainloop.stmts.as_slice()] {
            for (param, rows, cols, column_major) in [
                ("input_0", 64, 32, orientation.0),
                ("input_1", 32, 64, orientation.1),
            ] {
                let mut hits = vec![0_usize; rows * cols];
                let mut statements = 0;
                for statement in stage {
                    let Stmt::AsyncCopy {
                        src_param,
                        tile_row,
                        tile_col,
                        element_index,
                        copy_bytes,
                        ..
                    } = statement
                    else {
                        continue;
                    };
                    if src_param != param {
                        continue;
                    }
                    statements += 1;
                    assert_eq!(*copy_bytes, 16);
                    for y in 0..4 {
                        for x in 0..32 {
                            assert_eq!(eval(element_index, x, y).rem_euclid(8), 0);
                            let row = usize::try_from(eval(tile_row, x, y)).unwrap();
                            let col = usize::try_from(eval(tile_col, x, y)).unwrap();
                            for lane in 0..8 {
                                let (row, col) = if column_major {
                                    (row + lane, col)
                                } else {
                                    (row, col + lane)
                                };
                                assert!(row < rows && col < cols);
                                hits[row * cols + col] += 1;
                            }
                        }
                    }
                }
                assert_eq!(statements, 2, "two vector rounds per operand and thread");
                assert!(
                    hits.iter().all(|&n| n == 1),
                    "every generated operand element exactly once"
                );
            }
        }
        assert!(matches!(body[kloop + 1], Stmt::AsyncWait));
        assert!(matches!(body[kloop + 2], Stmt::Barrier));
        let exchange = body
            .iter()
            .position(|s| matches!(s, Stmt::ConvertLayout { .. }))
            .unwrap();
        assert!(exchange > kloop + 2);
        assert!(matches!(body[exchange + 1], Stmt::Barrier));
        let mut hits = vec![0_usize; 64 * 64];
        let mut stores = 0;
        for statement in body {
            if let Stmt::StoreGlobalPredicated { element_index, .. } = statement {
                stores += 1;
                for y in 0..4 {
                    for x in 0..32 {
                        let flat = usize::try_from(eval(element_index, x, y)).unwrap();
                        let (row, col) = (flat / 256, flat % 256);
                        assert!(row < 64 && col < 64);
                        hits[row * 64 + col] += 1;
                    }
                }
            }
        }
        assert_eq!(stores, 32);
        assert!(hits.iter().all(|&n| n == 1));
        let ptx = crate::ptx::PtxGraph::from(tiles)
            .with_target(crate::ptx::PtxTarget::sm80())
            .to_ptx();
        assert_eq!(ptx.matches("wmma.mma").count(), 8);
        let drain = ptx.rfind("cp.async.wait_group 0;").unwrap();
        let exchange = ptx.find("wmma.store.d.").unwrap();
        assert!(drain < exchange);
    }
}
