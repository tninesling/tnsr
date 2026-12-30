use super::{Shape, common};
use crate::tile::{Dim, Expr};
use anyhow::Result;
fn eval(expr: &Expr, block: i64) -> i64 {
    match expr {
        Expr::BlockIdx(Dim::X) => block,
        Expr::Const(x) => *x,
        Expr::Add(x, y) => eval(x, block) + eval(y, block),
        Expr::Sub(x, y) => eval(x, block) - eval(y, block),
        Expr::Mul(x, y) => eval(x, block) * eval(y, block),
        Expr::FloorDiv(x, y) => eval(x, block) / i64::try_from(*y).unwrap(),
        _ => panic!("unexpected extent {expr:?}"),
    }
}

#[test]
fn window_tile_pruning_is_complete_and_symmetric() -> Result<()> {
    for s in [64, 128, 192, 320, 1024, 8192, 12_288, 16_384] {
        for window in [1, 2, 31, 63, 64, 65, 66, 128, 192, 512, s - 1, s] {
            if window > s {
                continue;
            }
            let shape = Shape {
                window,
                ..Shape::tiled(1, 1, s)?
            };
            let blocks = i64::try_from(s / 64)?;
            let keys = common::key_tiles(shape);
            let queries = common::tile_count(
                shape,
                Expr::Sub(
                    Box::new(Expr::Const(blocks)),
                    Box::new(Expr::BlockIdx(Dim::X)),
                ),
            );
            for q in 0..blocks {
                let visited: Vec<_> = (0..eval(&keys, q))
                    .map(|i| eval(&common::key_base(shape, Expr::Const(i)), q) / 64)
                    .collect();
                assert_eq!(visited[0], if window == s { 0 } else { q });
                assert!(visited.iter().all(|k| (0..blocks).contains(k)));
                for k in 0..blocks {
                    let intersects = k <= q && q * 64 < k * 64 + 63 + i64::try_from(window)?;
                    assert_eq!(visited.contains(&k), intersects);
                    assert_eq!(k <= q && q < k + eval(&queries, k), intersects);
                }
            }
        }
    }
    Ok(())
}
