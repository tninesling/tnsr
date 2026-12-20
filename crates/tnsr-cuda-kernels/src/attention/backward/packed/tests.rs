use super::*;
use std::collections::HashSet;
fn address(shape: Shape, bh: usize, s: usize, d: usize, w: usize) -> usize {
    ((bh / shape.heads * SEQUENCE + s) * (3 * shape.heads * TILE))
        + w * shape.heads * TILE
        + (bh % shape.heads) * TILE
        + d
}
fn eval(expr: &Expr, bh: usize, sequence: usize, feature: usize) -> i64 {
    match expr {
        Expr::Const(x) => *x,
        Expr::Var(x) if x == "sequence" => sequence as i64,
        Expr::Var(x) if x == "feature" => feature as i64,
        Expr::BlockIdx(Dim::Y) => bh as i64,
        Expr::Add(a, b) => eval(a, bh, sequence, feature) + eval(b, bh, sequence, feature),
        Expr::Mul(a, b) => eval(a, bh, sequence, feature) * eval(b, bh, sequence, feature),
        Expr::FloorDiv(a, n) => eval(a, bh, sequence, feature) / (*n as i64),
        Expr::Mod(a, n) => eval(a, bh, sequence, feature) % (*n as i64),
        _ => panic!("unexpected packed address expression {expr:?}"),
    }
}
#[test]
fn packed_backward_windows_and_transpose_have_complete_disjoint_ownership() -> Result<()> {
    // Exhaustive mixed-radix coverage, not sampled addresses. The inverse is
    // (b,s,window,h,d), so the same proof applies to every admitted B/H.
    let shape = Shape {
        batch: 2,
        heads: 3,
        sequence: 512,
        window: 512,
    };
    let mut seen = HashSet::new();
    for bh in 0..shape.bh() {
        for s in 0..SEQUENCE {
            for w in 0..3 {
                for d in 0..TILE {
                    let index = address(shape, bh, s, d, w);
                    assert_eq!(
                        eval(
                            &packed_index(
                                shape,
                                Expr::Var("sequence".into()),
                                Expr::Var("feature".into()),
                                w
                            ),
                            bh,
                            s,
                            d
                        ),
                        index as i64
                    );
                    assert!(index < 3 * shape.elements() && seen.insert(index));
                    assert_eq!(index % TILE, d);
                    assert_eq!((index / TILE) % shape.heads, bh % shape.heads);
                    assert_eq!((index / (TILE * shape.heads)) % 3, w);
                    assert_eq!(
                        index / (3 * TILE * shape.heads),
                        bh / shape.heads * SEQUENCE + s
                    );
                }
            }
        }
    }
    assert_eq!(seen.len(), 3 * shape.elements());
    let mut transpose = HashSet::new();
    for feature in 0..TILE {
        for key in 0..TILE {
            let row_exchange = feature * TILE + key;
            let padded = key * TRANSPOSE_PITCH + feature;
            assert!(transpose.insert(padded));
            assert_eq!(row_exchange / TILE, feature);
            assert_eq!(
                (padded / TRANSPOSE_PITCH, padded % TRANSPOSE_PITCH),
                (key, feature)
            );
            assert!(
                TRANSPOSE_OFFSET + padded * 4 + 4 <= TRANSPOSE_OFFSET + TILE * TRANSPOSE_PITCH * 4
            );
        }
    }
    assert_eq!(transpose.len(), TILE * TILE);
    const {
        assert!(TRANSPOSE_OFFSET + TILE * TRANSPOSE_PITCH * 4 <= ROUND_OFFSET);
        assert!(ROUND_OFFSET + ROUND_ELEMENTS * 2 <= SHARED_BYTES);
    }
    // The lower 16KiB exchange and padded transpose never overlap. Scratch
    // overlays dead Q/dO/score storage only after the last causal-loop barrier.
    const {
        assert!(TILE * TILE * 4 <= TRANSPOSE_OFFSET);
    }
    Ok(())
}

#[test]
fn packed_backward_all_three_bh_scopes_cover_each_owned_row_once() -> Result<()> {
    for batch in [8, 16, 32] {
        let shape = Shape::new(batch, 8)?;
        let n = shape.elements();
        let mut rows = HashSet::new();
        for bh in 0..shape.bh() {
            for sequence in 0..SEQUENCE {
                for window in 0..3 {
                    // packed_index has feature only as its final additive coordinate,
                    // so each row writes the entire contiguous interval [base,base+64).
                    // Exhaust every row at every actual BH, not sampled heads/tiles.
                    let base = address(shape, bh, sequence, 0, window);
                    let last = address(shape, bh, sequence, TILE - 1, window);
                    assert_eq!(base % TILE, 0);
                    assert_eq!(last, base + TILE - 1);
                    assert!(last < 3 * n && rows.insert(base / TILE));
                    for feature in [0, TILE - 1] {
                        assert_eq!(
                            eval(
                                &packed_index(
                                    shape,
                                    Expr::Var("sequence".into()),
                                    Expr::Var("feature".into()),
                                    window
                                ),
                                bh,
                                sequence,
                                feature
                            ),
                            address(shape, bh, sequence, feature, window) as i64
                        );
                    }
                    // Exact inverse tuple separates Q/K/V, heads, sequences and batches.
                    assert_eq!(base / TILE % shape.heads, bh % shape.heads);
                    assert_eq!(base / (TILE * shape.heads) % 3, window);
                    assert_eq!(
                        base / (3 * TILE * shape.heads),
                        bh / shape.heads * SEQUENCE + sequence
                    );
                }
            }
        }
        assert_eq!(rows.len(), 3 * n / TILE);
        assert!(rows.iter().all(|&row| row < 3 * n / TILE));
        // Every original 64x64 per-head producer is a complete 16x256-thread
        // domain. Its local (row,column) and transposed (column,row) are bijective.
        let mut local = HashSet::new();
        for iteration in 0..16 {
            for thread in 0..THREADS {
                let index = iteration * THREADS + thread;
                let (row, column) = (index / TILE, index % TILE);
                assert!(row < TILE && column < TILE && local.insert((row, column)));
                assert_eq!((column * TILE + row) / TILE, column);
                assert_eq!((column * TILE + row) % TILE, row);
            }
        }
        assert_eq!(local.len(), TILE * TILE);
    }
    Ok(())
}

#[test]
fn packed_layout_requires_three_distinct_windows_and_sources() -> Result<()> {
    let shape = Shape::new(8, 8)?;
    let tree = |third| {
        Join::Add(
            Box::new(Join::Input(0)),
            Box::new(Join::Add(
                Box::new(Join::Input(1)),
                Box::new(Join::Input(third)),
            )),
        )
    };
    let mut packing = Packing {
        shape: &[8, 512, 1536],
        windows: [2, 0, 1],
        tree: &tree(2),
    };
    validate_region(&packing, shape)?;
    assert!(
        validate_region(
            &packing,
            Shape {
                window: 64,
                ..shape
            }
        )
        .is_err()
    );
    packing.windows = [1, 0, 1];
    assert!(validate_region(&packing, shape).is_err());
    packing.windows = [2, 0, 1];
    let duplicate = tree(0);
    packing.tree = &duplicate;
    assert!(validate_region(&packing, shape).is_err());
    Ok(())
}
