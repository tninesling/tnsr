//! Qualified exact packed epilogues; runtime admission remains fail-closed. Original WMMA rows stay opaque.
//! dKT is transposed by explicit scalar shared stores, never by relabeling a
//! row-only WMMA store as column-major. Runtime ownership is proved separately.
use super::*;
use crate::tensor::BinaryOp;
use anyhow::ensure;
#[derive(Clone, Debug)]
pub enum Join {
    Input(usize),
    Add(Box<Join>, Box<Join>),
}

/// Windows are listed in the order used by the original gradient addition tree.
pub struct Packing<'a> {
    pub shape: &'a [usize],
    pub windows: [usize; 3],
    pub tree: &'a Join,
}
const TRANSPOSE_OFFSET: usize = 16_384;
const TRANSPOSE_PITCH: usize = 65;
const ROUND_OFFSET: usize = 40_960;
const ROUND_ELEMENTS: usize = 512;

fn packed_index(shape: Shape, sequence: Expr, feature: Expr, window: usize) -> Expr {
    let bh = Expr::BlockIdx(Dim::Y);
    ((div(bh.clone(), shape.heads) * SEQUENCE + sequence) * (3 * shape.heads * TILE))
        + ix(window * shape.heads * TILE)
        + rem(bh, shape.heads) * TILE
        + feature
}
fn typed_view(
    dest: TileVar,
    arena: TileVar,
    offset: usize,
    dtype: DType,
    rows: usize,
    cols: usize,
    pitch: usize,
) -> Stmt {
    Stmt::ViewSharedArena {
        dest,
        arena,
        byte_offset: offset,
        dtype,
        rows,
        cols,
        layout: SharedLayout::row_major(pitch),
    }
}
fn round(b: &mut ScalarBuilder, scratch: TileVar, value: TileVar) -> TileVar {
    let slot = (Expr::ThreadIdx(Dim::Y) * 32usize + Expr::ThreadIdx(Dim::X)) * 2usize;
    b.store(sm(scratch), slot.clone(), value);
    b.load(sm(scratch), slot)
}
fn join(
    b: &mut ScalarBuilder,
    region: &Packing<'_>,
    tree: &Join,
    window: usize,
    active: TileVar,
    scratch: TileVar,
    root: bool,
) -> TileVar {
    match tree {
        Join::Input(i) => {
            if region.windows[*i] == window {
                active
            } else {
                b.value(ScalarExpr::Constant(0.))
            }
        }
        Join::Add(a, c) => {
            let a = join(b, region, a, window, active, scratch, false);
            let c = join(b, region, c, window, active, scratch, false);
            let sum = b.value(ScalarExpr::binary(
                ScalarBinaryOp::Arithmetic(BinaryOp::Add),
                a,
                c,
            ));
            if root { sum } else { round(b, scratch, sum) }
        }
    }
}
fn packed_store(
    b: &mut ScalarBuilder,
    region: &Packing<'_>,
    shape: Shape,
    window: usize,
    coordinate: (Expr, Expr),
    value: TileVar,
    scratch: TileVar,
) {
    // First round replaces the removed raw BF16 global checkpoint. Second
    // round is the original packer's selected padded CastBF16, including sNaNs.
    let raw = round(b, scratch, value);
    let padded = round(b, scratch, raw);
    let result = join(b, region, region.tree, window, padded, scratch, true);
    b.store(
        global("packed_gradient"),
        packed_index(shape, coordinate.0, coordinate.1, window),
        result,
    );
}
fn validate_region(region: &Packing<'_>, shape: Shape) -> Result<()> {
    shape.validate()?;
    ensure!(
        shape.sequence == SEQUENCE
            && shape.window == SEQUENCE
            && region.shape == [shape.batch, SEQUENCE, 3 * shape.heads * TILE],
        "pack shape mismatch"
    );
    let mut windows = region.windows;
    windows.sort_unstable();
    ensure!(
        windows == [0, 1, 2],
        "pack must own three distinct complete windows"
    );
    fn leaves(tree: &Join, out: &mut Vec<usize>) {
        match tree {
            Join::Input(i) => out.push(*i),
            Join::Add(a, b) => {
                leaves(a, out);
                leaves(b, out);
            }
        }
    }
    let mut ids = Vec::new();
    leaves(region.tree, &mut ids);
    ids.sort_unstable();
    ensure!(
        ids == [0, 1, 2],
        "pack Join must use each raw source exactly once"
    );
    Ok(())
}

/// Both layouts consume the same FP32 exchange. Only packed output needs
/// BF16 checkpoints and a tile to transpose dK into sequence order.
pub(super) struct Output<'a> {
    shape: Shape,
    packing: Option<(&'a Packing<'a>, TileVar)>,
}

impl<'a> Output<'a> {
    pub(super) fn new(
        b: &mut ScalarBuilder,
        shape: Shape,
        arena: TileVar,
        packing: Option<&'a Packing<'a>>,
    ) -> Self {
        let packing = packing.map(|region| {
            let scratch = b.var();
            b.stmts.insert(
                1,
                typed_view(
                    scratch,
                    arena,
                    ROUND_OFFSET,
                    DType::BF16,
                    1,
                    ROUND_ELEMENTS,
                    ROUND_ELEMENTS,
                ),
            );
            (region, scratch)
        });
        Self { shape, packing }
    }
    fn store(&self, b: &mut ScalarBuilder, window: usize, index: Expr, value: TileVar) {
        let row = Expr::BlockIdx(Dim::X) * TILE + div(index.clone(), TILE);
        let feature = rem(index, TILE);
        if let Some((region, scratch)) = self.packing {
            packed_store(
                b,
                region,
                self.shape,
                window,
                (row, feature),
                value,
                scratch,
            );
        } else {
            let dest = if window == 0 { "d_query" } else { "d_value" };
            b.store(
                global(dest),
                dense_index_at(self.shape.sequence, row, feature),
                value,
            );
        }
    }
    pub(super) fn store_rows(
        &self,
        b: &mut ScalarBuilder,
        prefix: &str,
        exchange: TileVar,
        value: TileVar,
        window: usize,
    ) -> Result<()> {
        distribute(b, prefix, |b, index| {
            b.stmts.push(Stmt::LoadScalar {
                dest: value,
                source: sm(exchange),
                index: index.clone(),
            });
            self.store(b, window, index, value);
            Ok(())
        })
    }
    pub(super) fn store_keys(
        &self,
        b: &mut ScalarBuilder,
        arena: TileVar,
        exchange: TileVar,
        value: TileVar,
    ) -> Result<()> {
        let transpose = self.packing.map(|_| {
            let tile = b.var();
            b.stmts.insert(
                1,
                typed_view(
                    tile,
                    arena,
                    TRANSPOSE_OFFSET,
                    DType::F32,
                    TILE,
                    TILE,
                    TRANSPOSE_PITCH,
                ),
            );
            tile
        });
        let name = b.loop_name("store_dkey_transposed");
        distribute_named(b, name.clone(), |b, index| {
            let feature = div(index.clone(), TILE);
            let local = rem(index.clone(), TILE);
            b.stmts.push(Stmt::LoadScalar {
                dest: value,
                source: sm(exchange),
                index,
            });
            if let Some(tile) = transpose {
                b.store(sm(tile), local * TRANSPOSE_PITCH + feature, value);
            } else {
                let key = Expr::BlockIdx(Dim::X) * TILE + local;
                b.store(
                    global("d_key_transposed"),
                    (Expr::BlockIdx(Dim::Y) * TILE + feature) * self.shape.sequence + key,
                    value,
                );
            }
            Ok(())
        })?;
        if let Some(tile) = transpose {
            b.barrier();
            distribute_named(b, format!("{name}_packed"), |b, index| {
                let address = div(index.clone(), TILE) * TRANSPOSE_PITCH + rem(index.clone(), TILE);
                let value = b.load(sm(tile), address);
                self.store(b, 1, index, value);
                Ok(())
            })?;
        }
        Ok(())
    }
}

pub fn dquery_ir(shape: Shape, layout: ReadLayout, region: &Packing<'_>) -> Result<TileIR> {
    validate_region(region, shape)?;
    super::d_query(
        shape,
        layout.into(),
        layout,
        Transport::Async16,
        Some(region),
    )
}
pub fn dkeyvalue_ir(shape: Shape, layout: ReadLayout, region: &Packing<'_>) -> Result<TileIR> {
    validate_region(region, shape)?;
    super::d_key_value(
        shape,
        layout.into(),
        layout,
        Transport::Async16,
        Some(region),
    )
}

#[cfg(test)]
mod tests;
