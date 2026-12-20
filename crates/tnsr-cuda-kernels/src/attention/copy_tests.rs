use super::{ReadLayout, Shape, Transport, common::*};
use crate::tile::*;
use anyhow::Result;
use std::collections::HashMap;
fn eval(
    expr: &Expr,
    env: &HashMap<String, usize>,
    x: usize,
    y: usize,
    bx: usize,
    by: usize,
) -> usize {
    match expr {
        Expr::Const(value) => usize::try_from(*value).unwrap(),
        Expr::ThreadIdx(Dim::X) => x,
        Expr::ThreadIdx(Dim::Y) => y,
        Expr::BlockIdx(Dim::X) => bx,
        Expr::BlockIdx(Dim::Y) => by,
        Expr::Var(name) => env[name],
        Expr::Add(a, b) => eval(a, env, x, y, bx, by) + eval(b, env, x, y, bx, by),
        Expr::Sub(a, b) => eval(a, env, x, y, bx, by) - eval(b, env, x, y, bx, by),
        Expr::Mul(a, b) => eval(a, env, x, y, bx, by) * eval(b, env, x, y, bx, by),
        Expr::FloorDiv(a, n) => eval(a, env, x, y, bx, by) / n,
        Expr::Mod(a, n) => eval(a, env, x, y, bx, by) % n,
        other => panic!("unexpected transport index expression {other:?}"),
    }
}

#[test]
fn online_async16_full_copy_coverage_alignment_and_byte_bounds() -> Result<()> {
    for shape in [
        Shape::new(8, 8)?,
        Shape::new(16, 8)?,
        Shape::new(32, 8)?,
        Shape::new(4, 16)?,
    ] {
        for layout in [ReadLayout::HeadMajor, ReadLayout::SequenceMajor] {
            for column_major in [false, true] {
                let mut b = ScalarBuilder::default();
                let target = b.var();
                stage_with_transport(
                    &mut b,
                    shape,
                    layout,
                    Stage {
                        prefix: "proof",
                        source: "query",
                        row_base: Expr::BlockIdx(Dim::X) * 64usize,
                        dest: target,
                        column_major,
                    },
                    Transport::Async16,
                )?;
                let [
                    Stmt::ForLoop {
                        loop_var,
                        end,
                        body,
                        ..
                    },
                ] = b.stmts.as_slice()
                else {
                    panic!("expected exact two-round transport loop")
                };
                assert!(matches!(end, Expr::Const(2)));
                let [
                    Stmt::AsyncCopy {
                        element_index,
                        row,
                        col,
                        tile_row,
                        tile_col,
                        layout: bounds,
                        copy_bytes,
                        ..
                    },
                ] = body.stmts.as_slice()
                else {
                    panic!("expected one raw-copy instruction per round")
                };
                assert_eq!(*copy_bytes, 16);
                assert_eq!((bounds.rows, bounds.cols), (512, 64));
                assert_eq!(
                    bounds.row_stride,
                    if layout == ReadLayout::HeadMajor {
                        64
                    } else {
                        shape.heads * 64
                    }
                );
                let mut coverage = [0_u8; 4096];
                let mut environment = HashMap::new();
                for by in 0..shape.bh() {
                    for bx in 0..8 {
                        for round in 0..2 {
                            environment.insert(loop_var.clone(), round);
                            for y in 0..8 {
                                for x in 0..32 {
                                    let source = eval(element_index, &environment, x, y, bx, by);
                                    let r = eval(row, &environment, x, y, bx, by);
                                    let c = eval(col, &environment, x, y, bx, by);
                                    let tr = eval(tile_row, &environment, x, y, bx, by);
                                    let tc = eval(tile_col, &environment, x, y, bx, by);
                                    let physical = if column_major {
                                        tc * 64 + tr
                                    } else {
                                        tr * 64 + tc
                                    };
                                    assert!(r < 512 && c + 7 < 64 && tr < 64 && tc < 64);
                                    assert!(source.is_multiple_of(8) && physical.is_multiple_of(8));
                                    assert!(
                                        source + 7 < shape.elements() && physical * 2 + 16 <= 8192
                                    );
                                    let local = (round * 256 + y * 32 + x) * 8;
                                    assert_eq!(
                                        physical, local,
                                        "column-major coordinates must preserve physical row-key order"
                                    );
                                    for offset in 0..8 {
                                        let expected = match layout {
                                            ReadLayout::HeadMajor => {
                                                (by * 512 + r) * 64 + c + offset
                                            }
                                            ReadLayout::SequenceMajor => {
                                                ((by / shape.heads * 512 + r) * shape.heads
                                                    + by % shape.heads)
                                                    * 64
                                                    + c
                                                    + offset
                                            }
                                        };
                                        assert_eq!(source + offset, expected);
                                        if by == 0 && bx == 0 {
                                            coverage[physical + offset] += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                assert!(coverage.iter().all(|&count| count == 1));
            }
        }
    }
    Ok(())
}
